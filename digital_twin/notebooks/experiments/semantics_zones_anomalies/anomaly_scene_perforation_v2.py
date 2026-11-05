# %% [markdown]
# # 1. Sunshield Perforation Severity Scenes
# Treat perforation severity as a distribution (D-apmc5-386): for each fault registry v3 recurrence band draw a seeded sample of impactors from the impact environment, size each draw's hole and spray by the CP2 perforation relations (D-apmc5-367), and state the hole footprint at the inspector ranges with its resolvable and extrapolated fractions. Render one scene per band at the median hole and one at the 90th-percentile hole with the hole cut through both layer-1 meshes, measure observability per capture and channel as V1 does (D-apmc5-346, D-apmc5-376), and trace whether any camera ray passes the hole to layer 2. Test content for cards G1-24, G1-12S and G1-26; nothing here is published before the owner's CP4 and CP5b reviews.

# %% [markdown]
# ## Contents
# - [2. Setup & Pins](#2-setup--pins)
# - [3. Severity Distribution](#3-severity-distribution)
# - [4. Host Stage & Materials](#4-host-stage--materials)
# - [5. Scene Composition](#5-scene-composition)
# - [6. Validation Renders](#6-validation-renders)
# - [7. RGB & Range Observability](#7-rgb--range-observability)
# - [8. LWIR Channel & Through View](#8-lwir-channel--through-view)
# - [9. Packaging](#9-packaging)
# - [10. Results & Compute](#10-results--compute)

# %% [markdown]
# ## 2. Setup & Pins

# %% [markdown]
# ### 2.1 Imports
# Load the libraries this experiment uses, each with its role.

# %%
# Load the libraries this experiment uses, each with its role.
print('[anomaly_scene_perforation_v2] Load the libraries this experiment uses, each with its role', flush=True)
import csv  # footprint rows and raw manifest
import hashlib  # capture input digests
import json  # records and sidecars
import math  # geometry
import os  # documented run parameters
import shutil  # copy masks into the scene folders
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
import warp as wp  # GPU ray tracing of the LWIR scene and the through-view rays
import yaml  # configuration files
from IPython.display import display  # tables in the executed notebook
from pxr import Sdf, Usd, UsdGeom  # composition and layer inspection
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
import dtlib  # the package this notebook runs from
from dtlib import anomaly_scene as scene_lib  # pins, cameras, line of sight, roots, truth and packaging
from dtlib import container  # Kit capture steps inside this allocation
from dtlib import damage_layer as dl  # micro-mesh damage layers and isolation checks
from dtlib import fault_registry  # registry validation
from dtlib import film_spot as fs  # CP3 spot knobs
from dtlib import lwir  # LWIR scene render (session A, D-apmc5-376)
from dtlib import lwir_sensor as ls  # LWIR camera chain from the inspector specification v1.1
from dtlib import perforation as pf  # band draws, CP2 hole and spray rules, CP2 envelope, CP3 spot and cell temperatures
from dtlib import sensor_model  # inspector camera noise and range channel
from dtlib import spectral  # CIE tables
from dtlib import telemetry  # background compute sampler
from programs.anomaly_surface import MeshFaces, world_triangles  # host faces and scene triangles
from programs.anomaly_visibility import measure_pair  # matched-pair observability
from programs.fault_inject import selected_meshes  # meshes by semantic class

print(f"[perforation imports] python={sys.version.split()[0]} numpy={np.__version__} cupy={cp.__version__} warp={wp.config.version} pandas={pd.__version__} dtlib={Path(dtlib.__file__).parent}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob comes from the environment with its documented default. Band draws are seeded from the project seed, the global anomaly id and the band; scene j takes the global anomaly id plus j for its site and sensor draws.

# %%
# Resolve the run parameters, assert the GPU and start the compute sampler.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent
STUDY, EXPERIMENT = "semantics_zones_anomalies", "anomaly_scene_perforation_v2"
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
TARGET = os.environ.get("DT_TARGET", "jwst")
SEED = int(os.environ.get("DT_SEED", "50"))
GID = int(os.environ.get("DT_PERF_GLOBAL_ANOMALY_ID", "1"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
CP3_ATTEMPT = Path(os.environ["DT_CP3_ATTEMPT"]).resolve()


def attempt_id(path: Path) -> str:
    """The attempt id of an attempt root, whether a working attempt or the attempt folder of its sealed record."""
    return path.parent.name if path.name == "attempt" else path.name


def sibling_attempts(path: Path, pattern: str) -> list[Path]:
    """Attempt roots beside an attempt, working or sealed, whose ids match the pattern."""
    base = path.parent.parent if path.name == "attempt" else path.parent
    return sorted(c / "attempt" if (c / "attempt").is_dir() else c for c in base.glob(pattern))
CP2_ATTEMPT_ENV = os.environ.get("DT_CP2_ATTEMPT", "")  # empty reads the registry's --cp2-attempt run
REGISTRY_V3 = PACKAGE_ROOT / os.environ.get("DT_PERF_REGISTRY", "config/targets/jwst/fault_registry_v3.yaml")
FAMILY_ID = os.environ.get("DT_PERF_FAMILY", "film_perforation_spray")
BANDS_ENV = os.environ.get("DT_PERF_BANDS", "")  # empty takes every band of the family
BAND_DRAWS = int(os.environ.get("DT_PERF_BAND_DRAWS", "256"))  # impactors drawn per band
RENDER_PERCENTILES = [float(v) for v in os.environ.get("DT_PERF_RENDER_PERCENTILES", "50,90").split(",")]  # hole percentiles rendered per band, nearest rank
THROUGH_CUT = os.environ.get("DT_PERF_THROUGH_CUT", "camera_line")  # where the film hole sits: on the camera line through the face hole, or on the stack normal as V1
THROUGH_ACROSS = int(os.environ.get("DT_PERF_THROUGH_ACROSS", "32"))  # through-view ray grid points across the hole diameter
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
RENDER_PRESETS = os.environ.get("DT_SCENES_RENDER_PRESETS", "family" if RUN_MODE == "test" else "all")  # six scenes per run, so test mode renders the family preset only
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
LWIR_DETECT_SIGMA = float(os.environ.get("DT_LWIR_DETECT_SIGMA", str(RANGE_DETECT_SIGMA)))  # same rule for the thermal channel: contrast beyond this many measured NETD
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
if THROUGH_CUT not in {"camera_line", "stack_normal"}:
    raise ValueError(f"DT_PERF_THROUGH_CUT must be camera_line or stack_normal, received {THROUGH_CUT!r}")
if BAND_DRAWS < 1 or not RENDER_PERCENTILES or any(not 0 < p <= 100 for p in RENDER_PERCENTILES):
    raise ValueError(f"DT_PERF_BAND_DRAWS={BAND_DRAWS} must be positive and DT_PERF_RENDER_PERCENTILES={RENDER_PERCENTILES} must lie in (0, 100]")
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
for folder in tqdm((SCENES, TABLES, FIGURES, PROBE, LWIR_ROOT), desc='anomaly_scene_perforation_v2: Resolve the run parameters, as', leave=False):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
wp.init()
sampler = telemetry.Sampler(interval_s=POLL_S, device_uuid=GPU_UUID).start()
sampler.set_phase("pins")
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "notebooks", "config"], cwd=PACKAGE_ROOT, capture_output=True, text=True).stdout.strip()
print(f"[perforation params] mode={RUN_MODE} target={TARGET} seed={SEED} gid={GID} family={FAMILY_ID} draws_per_band={BAND_DRAWS} render_percentiles={RENDER_PERCENTILES} through_cut={THROUGH_CUT} through_across={THROUGH_ACROSS} reference_view={REFERENCE_VIEW} lighting={LIGHTING_PRESET} render_presets={RENDER_PRESETS} attempt={ATTEMPT_ROOT.name} commit={commit} dirty={bool(dirty)}", flush=True)
print(f"[perforation params] hole_map_radii={HOLE_MAP_RADII} hole_rings={HOLE_RINGS} deposit_map_radii={DEPOSIT_MAP_RADII} deposit_rings={DEPOSIT_RINGS} spot_mode={SPOT_MODE} exposure_stops={EXPOSURE_STOPS} range_sigma={RANGE_DETECT_SIGMA} lwir_sigma={LWIR_DETECT_SIGMA} cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ### 2.3 Configuration & Registry
# Load the target configuration, validate fault registry v3 for the family's severity bands and physics runs, and read the CP3 thermal configuration for the sunshield layer order.

# %%
# Load the configuration, registry v3 and the CP3 layer order.
sha256_file = scene_lib.sha256_file
config = scene_lib.load_target_config(PACKAGE_ROOT, TARGET)
registry = fault_registry.load(REGISTRY_V3)
problems = fault_registry.validate(registry, PACKAGE_ROOT)["problems"]
for problem in tqdm(problems, desc='anomaly_scene_perforation_v2: Load the configuration, regist', leave=False):
    print(f"[perforation registry problem] {problem}", flush=True)
if problems:
    raise RuntimeError(f"{REGISTRY_V3} has {len(problems)} problems")
family = registry["families"]["visual"][FAMILY_ID]
all_bands = family["severity"]["bands"]
wanted = [b.strip() for b in BANDS_ENV.split(",") if b.strip()] or [b["id"] for b in all_bands]
unknown = [b for b in wanted if b not in {x["id"] for x in all_bands}]
if unknown:
    raise RuntimeError(f"bands {unknown} are not severity bands of {FAMILY_ID}: {[b['id'] for b in all_bands]}")
bands = [b for b in all_bands if b["id"] in wanted]
cp2_run = next(r for r in family["physics_runs"] if "cp2" in r["role"])
CP2_ATTEMPT = Path(CP2_ATTEMPT_ENV or cp2_run["attempt"]).resolve()
IMPACT_ATTEMPT = Path(family["severity"]["attempt"]).resolve()
severity_doc = yaml.safe_load((PACKAGE_ROOT / registry["impact_severity"]["source"].split("#")[0]).read_text(encoding="utf-8"))
thermal_cfg = yaml.safe_load(THERMAL_CONFIG.read_text(encoding="utf-8"))
MEMBRANES, COPIES = thermal_cfg["membranes"]["prims"], thermal_cfg["membranes"]["coated_copies"]
L1_FACE_ROOT, L1_FILM_ROOT, L2_FACE_ROOT, L2_FILM_ROOT = COPIES[0], MEMBRANES[0], COPIES[1], MEMBRANES[1]
LAYER_OF = {prim: i + 1 for i, prim in enumerate(MEMBRANES)} | {COPIES[0]: 1, COPIES[1]: 2}  # layer roots; every mesh beneath a root, damage subtrees included, belongs to its layer
truth_schema = json.loads((PACKAGE_ROOT / config["truth_schema"]).read_text(encoding="utf-8"))
for b in bands:
    print(f"[perforation registry] {REGISTRY_V3.name} status={registry['status']} family={FAMILY_ID} band={b['id']} recurrence_years={b['recurrence_years']} energy_j={b['energy_j']:.4g} interval_j={[round(v, 4) for v in b['energy_k_interval_j']]}", flush=True)
print(f"[perforation inputs] cp2={attempt_id(CP2_ATTEMPT)} impact={attempt_id(IMPACT_ATTEMPT)} cp3={attempt_id(CP3_ATTEMPT)} attitude={severity_doc['attitude']} thermal_config={THERMAL_CONFIG.name}", flush=True)
print(f"[perforation layers] layer1 face={L1_FACE_ROOT} film={L1_FILM_ROOT}; layer2 face={L2_FACE_ROOT} film={L2_FILM_ROOT}; basis: {thermal_cfg['scene']['note']}", flush=True)

# %% [markdown]
# ### 2.4 Pinned Scene, Camera & Ranges
# Resolve the scene and inspector camera at their `versions/<version>` paths, read the camera model, the inspector ranges and the v1.1 pixel footprint table, and load the published reference view on the sun side of layer 1.

# %%
# Resolve the pins, camera model, ranges, footprint table and the sun-side reference view.
scene_pin = scene_lib.resolve_pin(config["scene_pin"], ASSETS_ROOT, CURRENT_CSV)
camera_pin = scene_lib.resolve_pin(config["inspector_camera"], ASSETS_ROOT, CURRENT_CSV)
for pin in tqdm((scene_pin, camera_pin), desc='anomaly_scene_perforation_v2: Resolve the pins, camera model', leave=False):
    print(f"[perforation pin] {pin['deliverable']}@{pin['version']} path={pin['versions_path']} manifest_sha256={pin['manifest_sha256'][:12]} current={pin['current_version']} pin_is_current={pin['pin_is_current']}", flush=True)
if Path(registry["target_stage"]).resolve() != Path(scene_pin["file"]).resolve():
    raise RuntimeError(f"registry v3 target stage {registry['target_stage']} differs from the configuration pin {scene_pin['file']}")
TARGET_STAGE = Path(scene_pin["file"])
model = scene_lib.camera_model(Path(camera_pin["file"]))
ranges = scene_lib.footprint_ranges(PACKAGE_ROOT / config["footprint_table"], config["ranges"])
spec = yaml.safe_load((PACKAGE_ROOT / config["inspector_spec"]).read_text(encoding="utf-8"))
spec_v11 = yaml.safe_load(LWIR_SPEC.read_text(encoding="utf-8"))
RESOLVABLE_PX = float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", str(spec_v11["observability"]["resolvable_pixels"]["value"])))
FOOTPRINT_V11 = PACKAGE_ROOT / spec_v11["observability"]["footprint_table"]
footprint_rows = list(csv.DictReader((PACKAGE_ROOT / config["footprint_table"]).open(encoding="utf-8", newline="")))
footprint_v11 = pd.read_csv(FOOTPRINT_V11)
range_rows = footprint_v11[footprint_v11.range_m.isin([float(r["range_m"]) for r in ranges.values()])].reset_index(drop=True)
if len(range_rows) != len(ranges):
    raise RuntimeError(f"{FOOTPRINT_V11.name} lacks rows for the inspector ranges {[r['range_m'] for r in ranges.values()]}")
PRESET_ROOT = Path(scene_pin["versions_path"]) / "validation_renders" / LIGHTING_PRESET
reference_views = {view["name"]: view for view in json.loads((PRESET_ROOT / "views.json").read_text(encoding="utf-8"))}
reference = reference_views[REFERENCE_VIEW]
reference_sidecar = json.loads((PRESET_ROOT / f"{REFERENCE_VIEW}.sidecar.json").read_text(encoding="utf-8"))
facing_point = np.asarray(reference["position"], dtype=np.float64)
spp, exposure, contract = int(reference_sidecar["total_spp"]), reference_sidecar["exposure"], PRESET_ROOT / "kit_contract.json"
cmf, illuminant = spectral.load_cmf(CIE_CMF), spectral.load_illuminant(CIE_ILLUMINANT)
print(f"[perforation camera] {model['width']}x{model['height']} focal_mm={model['focal_length_mm']} ifov_rad={model['ifov_rad']:.6g} resolvable_px={RESOLVABLE_PX} reference={REFERENCE_VIEW} position={np.round(facing_point, 3).tolist()} spp={spp} footprint_table={FOOTPRINT_V11.name}", flush=True)
display(range_rows[["range_m", "range_source", "footprint_m", "resolvable_m", "thermal_footprint_m", "thermal_resolvable_m"]])

# %% [markdown]
# ## 3. Severity Distribution
# Draw each band's impactor sample, size every draw's hole and spray by the CP2 relations, place the hole against the inspector pixel footprints, flag every draw outside the CP2 envelope, and pick the draws the scenes render.

# %% [markdown]
# ### 3.1 Environment, CP2 Tables & Envelope
# Read the impact-environment samples, the CP2 hole ladder and spray tables, check the CP2 footprint rule against its own table, and read the speed, film thickness, incidence and ratio range the CP2 film cases simulated.

# %%
# Load the environment samples and the CP2 relations and envelope.
sampler.set_phase("distribution")
samples_path = IMPACT_ATTEMPT / "outputs/samples" / f"{TARGET}__{severity_doc['attitude'].replace(' ', '_')}.parquet"
samples = pd.read_parquet(samples_path)
cp3_tables = CP3_ATTEMPT / "outputs/tables"
spot_in = pf.cp3_spot_inputs(cp3_tables)
FILM_M = spot_in["t_perf_m"]
holes_cp2 = pd.read_csv(CP2_ATTEMPT / "outputs/tables/hole_comparison.csv")
ladder = pf.hole_ladder(holes_cp2)
spray_cp2 = pd.read_csv(CP2_ATTEMPT / "outputs/tables/debris_spray.csv")
footprint_cp2 = pd.read_csv(CP2_ATTEMPT / "outputs/tables/debris_footprint.csv")
scenarios_cp2 = pd.read_csv(CP2_ATTEMPT / "outputs/tables/scenarios.csv")
fp_check = pf.footprint_check(spray_cp2, footprint_cp2)
fp_check["rows"].to_csv(TABLES / "spray_footprint_check.csv", index=False)
envelope = pf.cp2_envelope(scenarios_cp2, ladder)
DIST_GAP_M = float(pd.read_csv(cp3_tables / "scene_gaps.csv").query("pair == '1-2'").iloc[0]["centre_median_in"]) * pf.INCH_M
print(f"[perforation samples] {samples_path.name} rows={len(samples)} sha256={sha256_file(samples_path)[:12]} energy_j range {samples.energy_j.min():.3g} to {samples.energy_j.max():.3g}", flush=True)
print(f"[perforation CP2] ladder={ladder.dp_over_t.round(3).tolist()} dh_over_dp={ladder.dh_over_dp.round(4).tolist()} spray_cases={len(spray_cp2)} areal_worst_rel_error={fp_check['worst_rel_error']:.2e} tolerance={fp_check['tolerance']} reproduced={fp_check['reproduced']}", flush=True)
print(f"[perforation CP2 envelope] speed_ms={envelope['speed_ms']} thickness_m={envelope['thickness_m']} incidence_deg={envelope['incidence_deg']} dp_over_t={envelope['dp_over_t']}; scene layer 1 film_m={FILM_M}; distribution spray gap_m={DIST_GAP_M:.5f} (CP3 scene centre median, layers 1 to 2)", flush=True)
if not fp_check["reproduced"]:
    raise RuntimeError(f"the footprint rule does not reproduce the CP2 table: worst relative error {fp_check['worst_rel_error']:.3g}")
display(pd.DataFrame([envelope]))

# %% [markdown]
# ### 3.2 Band Draws, Holes & Spray
# Each band draws its sample with its own seeded generator; each draw's hole comes from the CP2 ladder at its projectile-to-film ratio, its spray from the nearest CP2 case at the CP3 median gap, and its footprint from the v1.1 pixel table at each inspector range.

# %%
# Draw every band's sample and size each draw.
draw_frames = []
for band in tqdm(bands, desc="bands"):
    t0 = time.perf_counter()
    rng_band = np.random.default_rng(sensor_model.draw_seed(SEED, GID, "band_draws", band["id"]))
    draws = pf.band_draws(samples, band, BAND_DRAWS, rng_band)
    sized = []
    for row in draws.itertuples():
        ratio = row.diameter_m / FILM_M
        hole = pf.hole_diameter(ladder, ratio, row.diameter_m)
        spray = pf.spray_footprint(pf.spray_case(spray_cp2, ratio), footprint_cp2, row.mass_kg, DIST_GAP_M)
        sized.append({"dp_over_t": ratio, "dh_over_dp": hole["dh_over_dp"], "dh_m": hole["dh_m"], "spray_case": spray["case"], "r90_m": spray["r90_m"], "areal_kg_m2": spray["areal_kg_m2"]})
    draws = pd.concat([draws, pd.DataFrame(sized), pf.extrapolation_flags(draws, envelope, FILM_M)], axis=1)
    for rr in range_rows.itertuples():
        draws[f"rgb_px_{rr.range_m:g}m"] = draws.dh_m / rr.footprint_m
        draws[f"lwir_px_{rr.range_m:g}m"] = draws.dh_m / rr.thermal_footprint_m
    draw_frames.append(draws)
    print(f"[perforation band draws] band={band['id']} pool={int(draws.pool.iloc[0])} draws={len(draws)} unique_samples={draws.global_id.nunique()} speed_kms p50={draws.speed_ms.median() / 1e3:.1f} incidence_deg p50={draws.incidence_deg.median():.1f} dp_over_t p50={draws.dp_over_t.median():.2f} dh_um p50={draws.dh_m.median() * 1e6:.0f} p90={draws.dh_m.quantile(0.9) * 1e6:.0f} extrapolated={draws.extrapolated.mean():.3f} elapsed_s={time.perf_counter() - t0:.1f}", flush=True)
band_draws = pd.concat(draw_frames, ignore_index=True)
band_draws.to_parquet(TABLES / "band_draws.parquet", index=False)
band_draws.to_csv(TABLES / "band_draws.csv", index=False)
print(f"[perforation band draws saved] {TABLES / 'band_draws.csv'} rows={len(band_draws)} sha256={sha256_file(TABLES / 'band_draws.csv')[:12]}", flush=True)

# %% [markdown]
# ### 3.3 Distribution Summary
# Per band and inspector range: the hole median and 90th percentile, the fraction of draws resolvable (at least the specification's resolvable pixels) in the RGB and thermal cameras, and the fraction of draws outside the CP2 envelope by each criterion.

# %%
# Summarise the hole distribution per band and range.
dist_rows = []
for band_id, g in tqdm(band_draws.groupby("band", sort=False), desc='anomaly_scene_perforation_v2: Summarise the hole distributio', leave=False):
    for rr in range_rows.itertuples():
        dist_rows.append({"band": band_id, "range_m": rr.range_m, "draws": len(g), "pool": int(g.pool.iloc[0]), "dh_um_p50": g.dh_m.median() * 1e6, "dh_um_p90": g.dh_m.quantile(0.9) * 1e6,
                          "rgb_px_p50": g[f"rgb_px_{rr.range_m:g}m"].median(), "rgb_px_p90": g[f"rgb_px_{rr.range_m:g}m"].quantile(0.9), "rgb_resolvable_frac": float((g[f"rgb_px_{rr.range_m:g}m"] >= RESOLVABLE_PX).mean()),
                          "lwir_px_p50": g[f"lwir_px_{rr.range_m:g}m"].median(), "lwir_resolvable_frac": float((g[f"lwir_px_{rr.range_m:g}m"] >= RESOLVABLE_PX).mean()),
                          "r90_mm_p50": g.r90_m.median() * 1e3, "extrapolated_frac": float(g.extrapolated.mean()), "speed_extrapolated_frac": float(g.speed_extrapolated.mean()),
                          "thickness_extrapolated_frac": float(g.thickness_extrapolated.mean()), "incidence_extrapolated_frac": float(g.incidence_extrapolated.mean()), "ratio_extrapolated_frac": float(g.ratio_extrapolated.mean())})
distribution = pd.DataFrame(dist_rows)
distribution.to_csv(TABLES / "hole_distribution.csv", index=False)
for row in distribution.itertuples():
    print(f"[perforation distribution] band={row.band} range_m={row.range_m:g} dh_um p50={row.dh_um_p50:.0f} p90={row.dh_um_p90:.0f} rgb_px p50={row.rgb_px_p50:.3f} resolvable_frac={row.rgb_resolvable_frac:.3f} lwir_resolvable_frac={row.lwir_resolvable_frac:.3f} extrapolated={row.extrapolated_frac:.3f} (speed {row.speed_extrapolated_frac:.3f}, thickness {row.thickness_extrapolated_frac:.3f}, incidence {row.incidence_extrapolated_frac:.3f}, ratio {row.ratio_extrapolated_frac:.3f})", flush=True)
display(distribution)

# %% [markdown]
# ### 3.4 Distribution Figure
# Plot each band's hole-diameter distribution against the two-pixel resolvable size of the RGB camera at each inspector range; the sidecar carries the summary numbers.

# %%
# Draw the hole distributions with the resolvable sizes.
print('[anomaly_scene_perforation_v2] Draw the hole distributions with the resolvable sizes', flush=True)
figure, axes = plt.subplots(1, 2, figsize=(14, 4.8))
colours = ["#76b900", "#3a7bd5", "#d55e00", "#999999"]
edges = np.logspace(np.log10(band_draws.dh_m.min() * 1e6 * 0.9), np.log10(band_draws.dh_m.max() * 1e6 * 1.1), 40)
for colour, (band_id, g) in zip(colours, band_draws.groupby("band", sort=False)):
    axes[0].hist(g.dh_m * 1e6, bins=edges, histtype="step", color=colour, label=band_id, linewidth=1.6)
    xs = np.sort(g.dh_m.to_numpy() * 1e6)
    axes[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=colour, label=band_id)
for axis in axes:
    for rr, style in zip(range_rows.itertuples(), ("--", ":")):
        axis.axvline(RESOLVABLE_PX * rr.footprint_m * 1e6, color="#3a3a3a", linestyle=style, label=f"RGB {RESOLVABLE_PX:g} px at {rr.range_m:g} m")
    axis.set_xscale("log")
    axis.set_xlabel("hole diameter (um)")
axes[0].set_ylabel("draws")
axes[1].set_ylabel("cumulative fraction")
axes[0].legend(fontsize=7)
axes[0].set_title(f"hole diameter per band, {BAND_DRAWS} draws each")
axes[1].set_title("cumulative distribution")
figure.tight_layout()
figure.savefig(FIGURES / "hole_distribution.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "hole_distribution.sidecar.json", {"rows": distribution.to_dict(orient="records"), "resolvable_px": RESOLVABLE_PX, "footprint_table": str(FOOTPRINT_V11.relative_to(PACKAGE_ROOT)), "envelope": envelope, "run_id": ATTEMPT_ROOT.name})
plt.show()
print(f"[perforation figure] saved {FIGURES / 'hole_distribution.png'}", flush=True)

# %% [markdown]
# ### 3.5 Render Selection
# For each band take the draw at each rendered hole percentile by nearest rank; scene j takes the global anomaly id plus j.

# %%
# Pick the rendered draws.
selections = []
for band in tqdm(bands, desc='anomaly_scene_perforation_v2: Pick the rendered draws', leave=False):
    g = band_draws[band_draws.band == band["id"]].sort_values(["dh_m", "draw"], kind="stable").reset_index(drop=True)
    for pct in RENDER_PERCENTILES:
        rank = max(0, math.ceil(pct / 100 * len(g)) - 1)
        row = g.iloc[rank]
        j = len(selections)
        impactor = pf.draw_impactor(row, band)
        hole = pf.hole_diameter(ladder, row.dp_over_t, row.diameter_m)
        selections.append({"j": j, "gid": GID + j, "name": f"{TARGET}_perforation_{band['id']}_p{pct:g}", "band": band, "percentile": pct, "rank": rank, "impactor": impactor, "hole": hole, "hole_d": hole["dh_m"],
                           "dp_over_t": float(row.dp_over_t), "spray_case": pf.spray_case(spray_cp2, row.dp_over_t), "flags": {k: bool(row[k]) for k in ("speed_extrapolated", "thickness_extrapolated", "incidence_extrapolated", "ratio_extrapolated", "extrapolated")}})
selection_table = pd.DataFrame([{"scene": s["name"], "gid": s["gid"], "band": s["band"]["id"], "percentile": s["percentile"], "rank": s["rank"], "draw": s["impactor"]["draw"], "global_id": s["impactor"]["global_id"],
                                 "energy_j": s["impactor"]["energy_j"], "speed_kms": s["impactor"]["speed_ms"] / 1e3, "diameter_um": s["impactor"]["diameter_m"] * 1e6, "density_kgm3": s["impactor"]["density_kgm3"],
                                 "incidence_deg": s["impactor"]["incidence_deg"], "dp_over_t": s["dp_over_t"], "dh_um": s["hole_d"] * 1e6, "spray_case": s["spray_case"]["name"], **s["flags"]} for s in selections])
selection_table.to_csv(TABLES / "render_selection.csv", index=False)
for row in selection_table.itertuples():
    print(f"[perforation selection] scene={row.scene} gid={row.gid} rank={row.rank} energy_j={row.energy_j:.4g} speed_kms={row.speed_kms:.2f} diameter_um={row.diameter_um:.1f} dp_over_t={row.dp_over_t:.3f} dh_um={row.dh_um:.1f} extrapolated={row.extrapolated}", flush=True)
display(selection_table)

# %% [markdown]
# ### 3.6 CP3 Spot Reproduction
# Re-solve the CP3 reference spot with the CP3 functions and recorded inputs and compare its peak with the CP3 table before the same solve is applied at each scene's hole.

# %%
# Reproduce the CP3 reference spot.
print('[anomaly_scene_perforation_v2] Reproduce the CP3 reference spot', flush=True)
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
# ## 4. Host Stage & Materials
# Open the pinned stage once for every scene: its triangles for the line-of-sight test, the four layer meshes, the CP3 stack frame and the residue material.

# %% [markdown]
# ### 4.1 Pinned Stage & CP3 Frame
# Gather the stage's triangles, find the single mesh beneath each layer root, and rebuild the CP3 stack frame and patch numbering, proven by the patch areas of the CP3 temperature table.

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
mesh_faces = {path: MeshFaces(source_stage.GetPrimAtPath(path)) for path in (L1_FILM, L2_FACE, L2_FILM)}
print(f"[perforation stage] meters_per_unit={METERS_PER_UNIT} up={UP_AXIS} triangles={len(scene_triangles)} meshes={len(blocks)} sunshield_meshes={len(sunshield_meshes)}", flush=True)
print(f"[perforation CP3 frame] patch_m={patch_m} patches={cells.check['patches']} table={cells.check['table_patches']} area_max_rel_error={cells.check['area_max_rel_error']:.2e} normal_away_from_sun={np.round(STACK_NORMAL, 5).tolist()}", flush=True)
if cells.check["patches"] != cells.check["table_patches"] or cells.check["area_max_rel_error"] > CELL_AREA_RTOL:
    raise RuntimeError(f"the CP3 patch numbering does not reproduce: {cells.check}")
if float(STACK_NORMAL @ (facing_point - cells.frame[0])) >= 0:
    raise RuntimeError(f"reference view {REFERENCE_VIEW} is not on the sun side of layer 1")

# %% [markdown]
# ### 4.2 Residue Material & Lighting Presets
# The deposit takes the impactor residue material the target configuration names, checked against the shared raw manifest; the registry's lighting presets are read once for every scene.

# %%
# Resolve the residue material and the lighting presets.
raw_rows = {row["relpath"]: row for row in csv.DictReader(RAW_MANIFEST.open(encoding="utf-8", newline=""))}
impactor_optics = config["families"]["micrometeoroid_crater"]["impactor_optics"]
residue_name, residue = next(iter(impactor_optics.items()))
residue_table = Path(residue["table"])
raw_row = raw_rows.get(str(residue_table.relative_to(RAW_MANIFEST.parent)))
if raw_row is None or raw_row["sha256"] != sha256_file(residue_table):
    raise RuntimeError(f"residue optical constants differ from {RAW_MANIFEST}: {residue_table}")
residue_spec = {"table": residue_table, "metallic": float(residue["metallic"]), "roughness": float(residue["roughness"]), "roughness_basis": residue["roughness_basis"], "formula_samples": residue.get("formula_samples")}
lighting = scene_lib.lighting_presets(source_stage, registry, LIGHTING_PRESET)
render_presets = {"family": [LIGHTING_PRESET], "confounders": [row["preset"] for row in lighting if row["role"] in ("family_capture", "confounder")], "all": [row["preset"] for row in lighting]}[RENDER_PRESETS]
near_m = float(reference_sidecar["camera_params"]["cameraNearFar"][0]) * METERS_PER_UNIT
alpha_ref = max(spot_in["si_alpha"])
film_ref = min(spot_in["films"], key=lambda f: float(fs.sheet_conductance(ref["background_k"], f["r_warm"], f["rrr"], spot_in["lorenz"], spot_in["sides"], spot_in["kapton_k"], spot_in["t_spot_m"])))
print(f"[perforation residue] material={residue_name} table={residue_table.name} url={raw_row['source_url']} retrieved={raw_row['retrieved_at_utc']} metallic={residue_spec['metallic']} roughness={residue_spec['roughness']}", flush=True)
for row in tqdm(lighting, desc='anomaly_scene_perforation_v2: Resolve the residue material a', leave=False):
    print(f"[perforation lighting] preset={row['preset']} role={row['role']} confounder={row.get('confounder_id')} rendered={row['preset'] in render_presets}", flush=True)
print(f"[perforation spot choices] alpha={alpha_ref} film={film_ref['film']} capture_near_m={near_m}", flush=True)

# %% [markdown]
# ## 5. Scene Composition
# Build each selected scene: a seeded site on layer 1's sun face, its spacing, spray and spot, a camera line clear of other geometry and of the host mesh, the film hole on that line, the three leaves, the roots and the truth record.

# %% [markdown]
# ### 5.1 Camera Line Rule
# Candidate lines run from the site toward the published sun-side views of the family preset, taken in order of elevation above layer 1; the first whose every range passes the composer's line-of-sight test, which now includes the host mesh, is used. The diagnostic view, sized on the hole, sits on the close-up line.

# %%
# Define the camera line rule.
print('[anomaly_scene_perforation_v2] Define the camera line rule', flush=True)
def camera_line(site_point: np.ndarray, hole_d: float) -> dict:
    """The first sun-side camera line clear of other geometry and of the host mesh at every range, with every candidate's verdict."""
    site_m = site_point * METERS_PER_UNIT
    candidates = sorted((v for v in reference_views.values() if float(STACK_NORMAL @ (np.asarray(v["position"]) - site_point)) < 0),
                        key=lambda v: float(-STACK_NORMAL @ (np.asarray(v["position"]) - site_point) / np.linalg.norm(np.asarray(v["position"]) - site_point)), reverse=True)
    rows = []
    for candidate in tqdm(candidates, desc='anomaly_scene_perforation_v2: Define the camera line rule', leave=False):
        toward = np.asarray(candidate["position"], dtype=np.float64) * METERS_PER_UNIT
        trial = scene_lib.camera_presets(site_m, toward, ranges, model, LIGHTING_PRESET, METERS_PER_UNIT, config["require_semantic_classes"])
        trial.append(scene_lib.diagnostic_preset(site_m, toward, ranges[DIAGNOSTIC_ROLE]["range_m"], 1.0, DIAGNOSTIC_TARGET_PX, hole_d, model, LIGHTING_PRESET, METERS_PER_UNIT))
        sight = scene_lib.line_of_sight(scene_triangles, prims_per_triangle, site_m, L1_FACE, trial, METERS_PER_UNIT, OCCLUSION_TOLERANCE_M, include_host=True)
        elevation = math.degrees(math.asin(float(-STACK_NORMAL @ (toward / METERS_PER_UNIT - site_point) / np.linalg.norm(toward / METERS_PER_UNIT - site_point))))
        clear = all(row["clear"] for row in sight.values())
        rows.append({"candidate": candidate["name"], "elevation_deg": elevation, "clear": clear, "blocked_by_other": [n for n, r in sight.items() if not r["clear"] and not r.get("blocked_by_host")],
                     "blocked_by_host": [n for n, r in sight.items() if r.get("blocked_by_host")], "host_first_crossing_m": {n: r.get("host_first_crossing_m") for n, r in sight.items()}})
        if clear:
            return {"views": trial, "sight": sight, "candidate": candidate, "toward_m": toward, "elevation_deg": elevation, "rows": rows}
    return {"views": None, "rows": rows}


print(f"[perforation camera rule] candidates={len(reference_views)} preset={LIGHTING_PRESET} host_in_line_of_sight=True tolerance_m={OCCLUSION_TOLERANCE_M}", flush=True)

# %% [markdown]
# ### 5.2 Site, Spacing, Spray, Spot & Through-Cut
# Each attempt draws a layer-1 face site, crosses the stack along its normal for the film-to-film spacing to layer 2 (the CP3 convention), sizes the spray and the hot spot there, grows the deposit patch on layer 2's face, chooses the camera line, and grows the film's hole patch where that line meets layer 1's film; the two layer-1 meshes are one physical film, so their holes share one aperture along the inspector's line. A site that fails any step is replaced by the next draw.

# %%
# Define the site, spacing, spray, spot and through-cut steps.
def compose_site(sel: dict) -> dict:
    """The site, spacing, spray, spot, camera line and the three host patches of one selected draw."""
    rng = scene_lib.seeded_rng(SEED, sel["gid"])
    hole_d = sel["hole_d"]
    hole_extent = HOLE_MAP_RADII * hole_d / 2
    reasons = []
    for attempt in tqdm(range(scene_lib.SITE_ATTEMPTS), desc='anomaly_scene_perforation_v2: Define the site, spacing, spra', leave=False):
        faces, seed_face, frame, patch, evaluation, tries = scene_lib.choose_site(source_stage, [L1_FACE], 2 * hole_extent, facing_point, rng)
        point = np.asarray(frame[0])
        crossings = {path: pf.ray_hit(mesh_faces[path], point, STACK_NORMAL) for path in mesh_faces}
        if any(c is None for c in crossings.values()):
            reasons.append(f"attempt {attempt}: the stack normal misses {[p for p, c in crossings.items() if c is None]}")
            continue
        gap_m = abs(crossings[L2_FILM]["t"] - crossings[L1_FILM]["t"]) * METERS_PER_UNIT
        try:
            spray = pf.spray_footprint(sel["spray_case"], footprint_cp2, sel["impactor"]["mass_kg"], gap_m)
        except RuntimeError as error:
            reasons.append(f"attempt {attempt}: {error}")
            continue
        bg_l2 = float(cells.lookup(2, crossings[L2_FACE]["point"][None])[0][0])
        if not np.isfinite(bg_l2):
            reasons.append(f"attempt {attempt}: no CP3 layer 2 patch holds the deposit point")
            continue
        spot = pf.spot_profile(spot_in, hole_d, gap_m, alpha_ref, film_ref, bg_l2, SPOT, r_domain)
        deposit_extent = max(DEPOSIT_MAP_RADII * spray["r90_m"], spot["r_tenth_m"])
        line = camera_line(point, hole_d)
        if line["views"] is None:
            reasons.append(f"attempt {attempt}: no sun-side camera line is clear at every range")
            print(f"[perforation site] scene={sel['name']} attempt={attempt} refused=no clear camera line {line['rows']}", flush=True)
            continue
        cut_direction = (line["toward_m"] / METERS_PER_UNIT - point) / np.linalg.norm(line["toward_m"] / METERS_PER_UNIT - point) if THROUGH_CUT == "camera_line" else STACK_NORMAL
        try:
            deposit_site = pf.site_at_point(mesh_faces[L2_FACE], point, STACK_NORMAL, 2 * deposit_extent, scene_lib.MAX_PATCH_FACES)
            film_site = pf.site_at_point(mesh_faces[L1_FILM], point, cut_direction, 2 * hole_extent, scene_lib.MAX_PATCH_FACES)
        except RuntimeError as error:
            reasons.append(f"attempt {attempt}: {error}")
            print(f"[perforation site] scene={sel['name']} attempt={attempt} refused={error}", flush=True)
            continue
        film_centre = np.asarray(film_site["frame"][0])
        separation = (film_centre - point) * METERS_PER_UNIT
        along = float(separation @ STACK_NORMAL)
        lateral = float(np.linalg.norm(separation - along * STACK_NORMAL))
        off_line = float(np.linalg.norm(np.cross(separation, cut_direction)))
        through = {"rule": THROUGH_CUT, "cut_direction": cut_direction.tolist(), "face_to_film_normal_m": along, "face_to_film_lateral_m": lateral, "film_centre_off_cut_line_m": off_line,
                   "basis": "the Si-coated copy and the film are one physical film, so the film hole is placed where the cut line through the face hole meets the film"}
        return {"site": {"faces": faces, "seed_face": seed_face, "frame": frame, "patch": patch, "evaluation": evaluation, "choose_tries": tries, "attempt": attempt}, "crossings": crossings, "gap_m": gap_m,
                "spray": spray, "bg_l2": bg_l2, "spot": spot, "deposit_extent": deposit_extent, "deposit_site": deposit_site, "film_site": film_site, "line": line, "through_cut": through,
                "hole_extent": hole_extent, "hole_cell": pf.ring_aligned_cell(hole_extent, hole_d / 2, HOLE_RINGS), "site_m": point * METERS_PER_UNIT, "deposit_m": np.asarray(deposit_site["frame"][0]) * METERS_PER_UNIT}
    raise RuntimeError(f"scene {sel['name']}: no site holds the hole, deposit and a clear camera line in {scene_lib.SITE_ATTEMPTS} attempts: {reasons[-3:]}")


print(f"[perforation site rule] attempts={scene_lib.SITE_ATTEMPTS} max_patch_faces={scene_lib.MAX_PATCH_FACES} through_cut={THROUGH_CUT}", flush=True)

# %% [markdown]
# ### 5.3 Damage Layers, Read-Back & Roots
# Write one leaf layer per host: the through-hole on layer 1's sun face and on its film, and the deposit on layer 2's sun face, each checked for opinions only under its own subtree; read each hole back through composition; then compose the healthy and damaged roots and diff them.

# %%
# Define the leaf, read-back and root steps.
def write_scene(sel: dict, geo: dict) -> dict:
    """The three leaves, their read-back, the camera layer and both roots of one scene, with every isolation check."""
    key, hole_d, spray = f"A{sel['gid']:04d}", sel["hole_d"], geo["spray"]
    scene_root = SCENES / sel["name"]
    layer_root = scene_root / "layers"
    hole_field = pf.uniform_field(f"{spray['case']}_hole", geo["hole_extent"], geo["hole_cell"])
    deposit_field = pf.uniform_field(f"{spray['case']}_deposit", geo["deposit_extent"], spray["r90_m"] / DEPOSIT_RINGS / dl.MESH_CELL_FRACTION, spray["r90_m"])
    custom = {"content_label": "fault pack v2 test content, not pack content", "physics_attempt": attempt_id(CP2_ATTEMPT), "thermal_attempt": attempt_id(CP3_ATTEMPT), "severity_band": sel["band"]["id"], "hole_percentile": f"{sel['percentile']:g}"}
    leaves = {"hole_face": (L1_FACE, geo["site"], hole_field, {}, hole_d / 2, "damage_{key}_hole_face.usda", "HoleFace"),
              "hole_film": (L1_FILM, geo["film_site"], hole_field, {}, hole_d / 2, "damage_{key}_hole_film.usda", "HoleFilm"),
              "deposit": (L2_FACE, geo["deposit_site"], deposit_field, {"impactor_residue": residue_spec}, 0.0, "damage_{key}_deposit.usdc", "Deposit")}
    written, isolation_rows, readback_rows = {}, [], []
    for name, (host_path, where, field, specs, cut, filename, suffix) in leaves.items():
        t0 = time.perf_counter()
        path = layer_root / filename.format(key=key)
        record = dl.write_damage_layer(path, TARGET_STAGE, field, where["faces"], where["frame"], where["patch"], where["evaluation"], key, family["family_class"], specs, cmf, illuminant,
                                       custom_data={**custom, "leaf": name}, cut_radius_m=cut, subtree_name=f"Damage_{key}_{suffix}")
        record["isolation"] = dl.layer_isolation(path, record["subtree_root"], record["host_prim"])
        written[name] = record
        isolation_rows.append({"scene": sel["name"], "leaf": name, "check": "layer opinions", "status": record["isolation"]["status"], "specs_inside": record["isolation"]["specs_inside"], "specs_outside": len(record["isolation"]["specs_outside"]), "violations": len(record["isolation"]["violations"])})
        print(f"[perforation layer] scene={sel['name']} leaf={name} file={path.name} host={host_path} vertices={record['vertices']} faces={record['faces']} cut_faces={record['cut_faces']} spacing_um={record['vertex_spacing_m'] * 1e6:.2f} isolation={record['isolation']['status']} elapsed_s={time.perf_counter() - t0:.1f}", flush=True)
        if record["isolation"]["status"] != "PASS":
            raise RuntimeError(f"scene {sel['name']} leaf {name} carries opinions outside its subtree: {record['isolation']['violations'][:3]}")
    for name in tqdm(("hole_face", "hole_film"), desc='anomaly_scene_perforation_v2: Define the leaf, read-back and', leave=False):
        rec, where = written[name], leaves[name][1]
        root = Sdf.Layer.CreateAnonymous("readback")
        root.subLayerPaths = [str(layer_root / rec["layer"]), str(TARGET_STAGE)]
        readback = Usd.Stage.Open(root)
        mesh = UsdGeom.Mesh(readback.GetPrimAtPath(rec["patch_prim"]))
        local = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        used = np.unique(np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64))
        world = (np.c_[local, np.ones(len(local))] @ np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()), dtype=np.float64))[:, :3]
        centre, tangent, bitangent, _ = (np.asarray(v) for v in where["frame"])
        radius = np.hypot((world[used] - centre) @ tangent, (world[used] - centre) @ bitangent) * METERS_PER_UNIT
        readback_rows.append({"scene": sel["name"], "leaf": name, "inner_radius_m": float(radius.min()), "hole_radius_m": hole_d / 2, "rel_error": abs(float(radius.min()) / (hole_d / 2) - 1), "faces": rec["faces"], "cut_faces": rec["cut_faces"]})
    views = geo["line"]["views"]
    scene_root.mkdir(parents=True, exist_ok=True)
    camera_layer = scene_lib.write_camera_layer(scene_root / "cameras.usda", views, tuple(float(v) for v in reference_sidecar["camera_params"]["cameraNearFar"]), METERS_PER_UNIT, UP_AXIS)
    root_data = {"scene": sel["name"], "target": TARGET, "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "scene_manifest_sha256": scene_pin["manifest_sha256"], "content_label": custom["content_label"]}
    healthy_root = scene_lib.compose_root(scene_root / "healthy_scene.usda", ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "healthy"})
    damaged_root = scene_lib.compose_root(scene_root / "anomaly_scene.usda", [f"./layers/{rec['layer']}" for rec in written.values()] + ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS,
                                          {**root_data, "state": "damaged", "anomalies": ",".join(rec["layer"] for rec in written.values())})
    composed = dl.composed_diff(healthy_root, damaged_root, [rec["subtree_root"] for rec in written.values()], {rec["host_prim"]: rec["host_hole_faces"] for rec in written.values()})
    isolation_rows.append({"scene": sel["name"], "leaf": "all", "check": "composed diff", "status": composed["status"], "specs_inside": composed["added_prims"], "specs_outside": len(composed["added_outside_subtrees"]), "violations": len(composed["changed_outside_declared"]) + len(composed["missing_prims"])})
    scene_lib.write_json_atomic(scene_root / "isolation.json", {"leaves": {k: v["isolation"] for k, v in written.items()}, "composed": composed})
    if composed["status"] != "PASS":
        raise RuntimeError(f"scene {sel['name']}: the damaged composition changes the scene outside its declared subtrees and holes: {composed['changed_outside_declared'][:5]}")
    return {"key": key, "scene_root": scene_root, "layer_root": layer_root, "leaves": leaves, "written": written, "isolation_rows": isolation_rows, "readback_rows": readback_rows, "views": views,
            "camera_layer": camera_layer, "healthy_root": healthy_root, "damaged_root": damaged_root, "composed": composed, "custom": custom}


print(f"[perforation layer rule] hole leaves on {L1_FACE} and {L1_FILM}; deposit leaf on {L2_FACE}; residue={residue_name}", flush=True)

# %% [markdown]
# ### 5.4 Truth Record
# One truth record per scene carries the hole as its primary footprint and the deposit as its second, the severity fields registry v3 names, the distribution draw it renders, the through-cut rule, the CP2 and CP3 provenance and the sunshield extent deviation of the pinned stage (D-apmc5-348).

# %%
# Measure the scene deviation once and define the truth record.
print('[anomaly_scene_perforation_v2] Measure the scene deviation once and define the truth record', flush=True)
reference_dimensions = yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/reference_dimensions.yaml").read_text(encoding="utf-8"))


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


def hole_sources(sel: dict) -> list[dict]:
    """The selected draw's hole from the CP2 refinement run and every run-of-record attempt."""
    rows = []
    for attempt in tqdm(sibling_attempts(CP2_ATTEMPT, "sph_perforation_v1__*"), desc='anomaly_scene_perforation_v2: Measure the scene deviation on', leave=False):
        table = attempt / "outputs/tables/hole_comparison.csv"
        if not table.is_file():
            continue
        gates = pd.read_csv(attempt / "outputs/tables/gates.csv")
        row = pf.hole_diameter(pf.hole_ladder(pd.read_csv(table)), sel["dp_over_t"], sel["impactor"]["diameter_m"])
        rows.append({"scene": sel["name"], "attempt": attempt_id(attempt), "role": "refinement (scene)" if attempt == CP2_ATTEMPT else "run of record", "gates_passed": int(gates["pass"].sum()), "gates": len(gates),
                     "ladder_max_dp_over_t": row["ladder_range"][1], "nearest_case": row["nearest_case"], "dh_over_dp": row["dh_over_dp"], "dh_um": row["dh_m"] * 1e6, "outside_ladder": row["outside_ladder"]})
    if not rows:
        raise RuntimeError(f"no sph_perforation_v1 attempt with a hole comparison beside {CP2_ATTEMPT}; the truth record would carry no hole source")
    return rows


def build_truth(sel: dict, geo: dict, sc: dict, sources: list[dict]) -> tuple[dict, dict]:
    """The validated truth record and footprints of one scene."""
    written, spray, hole, spot = sc["written"], geo["spray"], sel["hole"], geo["spot"]
    footprints = {"hole": {"prim": L1_FACE, "anomaly_prim": written["hole_face"]["patch_prim"], "characteristic_size_m": sel["hole_d"], "footprint_shape": "disc", "through_hole": True, **frame_fields(geo["site"]["frame"]),
                           "meaning": "through-hole of the CP2 diameter in layer 1, cut through its sun face and its film along the camera line"},
                  "deposit": {"prim": L2_FACE, "anomaly_prim": written["deposit"]["patch_prim"], "characteristic_size_m": 2 * spray["r90_m"], "footprint_shape": "disc", "through_hole": False, **frame_fields(geo["deposit_site"]["frame"]),
                              "meaning": f"debris deposit on layer 2's sun face inside the r{spray['mass_percentile']:.0f} footprint"}}
    host_record = {"status": "resolved", "registry_family": FAMILY_ID, "family_class": family["family_class"], "semantic_class": SUNSHIELD_CLASS, "meshes": 3, "prims": [L1_FACE, L1_FILM, L2_FACE],
                   "site_selector": {"layer_order": str(THERMAL_CONFIG.relative_to(PACKAGE_ROOT)), "basis": "CP3 layer order with the Si-coated copies as the films' sun faces (D-apmc5-337)"}}
    band = sel["band"]
    truth = {"schema": "anomaly_scene_truth_v1", "status": "authored", "target": TARGET, "global_anomaly_id": sel["gid"], "anomaly_key": sc["key"], "family_class": family["family_class"], "registry_family": FAMILY_ID, "family": FAMILY_ID,
             "content_label": sc["custom"]["content_label"], "seed": SEED, "rng_seed": SEED + sel["gid"], "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")}, "host": host_record,
             **{k: v for k, v in footprints["hole"].items() if k != "meaning"}, "semantic_class": SUNSHIELD_CLASS,
             "characteristic_size_meaning": footprints["hole"]["meaning"], "footprints": footprints,
             "severity_band": band["id"], "impact_energy_j": sel["impactor"]["energy_j"], "severity_achieved": bool(band["energy_k_interval_j"][0] <= sel["impactor"]["energy_j"] <= band["energy_k_interval_j"][1]), "impactor": sel["impactor"],
             "physical": {"damage_diameter_m": sel["hole_d"], "relief_diameter_m": sel["hole_d"], "relief_meaning": "a flat film carries no relief; the hole edge is the only geometry change on layer 1", "depth_m": FILM_M,
                          "depth_meaning": "through the layer 1 film", "hole": hole, "spray": spray, "layer_gap_m": geo["gap_m"], "deposit_equivalent_thickness_m_at_impactor_density": spray["areal_kg_m2"] / sel["impactor"]["density_kgm3"],
                          "through_cut": geo["through_cut"], "distribution_draw": {"decision": "D-apmc5-386", "band_draws": BAND_DRAWS, "percentile": sel["percentile"], "rank": sel["rank"], "table": "outputs/tables/band_draws.csv", "cp2_envelope": envelope, "extrapolation": sel["flags"]}},
             "physics": {"run_of_record": "sph_perforation_v1", "attempt_id": attempt_id(CP2_ATTEMPT), "case": hole["nearest_case"], "spray_case": spray["case"], "rule": hole["rule"], "reproduction_check": {"spray_footprint": {k: v for k, v in fp_check.items() if k != "rows"}, "hole_readback": sc["readback_rows"]},
                         "run_of_record_attempts": sources, "decision": "D-apmc5-367"},
             "thermal": {"decision": "D-apmc5-368", "attempt_id": attempt_id(CP3_ATTEMPT), "spot": {k: v for k, v in spot.items() if k not in ("rc_m", "rise_k")}, "reference_reproduction": spot_repro, "profile": f"outputs/lwir/spot_profile_{sel['name']}.csv"},
             "damage_layer": {"layer": written["hole_face"]["layer"], "layer_sha256": written["hole_face"]["layer_sha256"], "subtree_root": written["hole_face"]["subtree_root"], "isolation": written["hole_face"]["isolation"]["status"],
                              "composed_isolation": sc["composed"]["status"], "leaves": {k: {kk: v[kk] for kk in ("layer", "layer_sha256", "subtree_root", "patch_prim", "host_prim", "host_hole_faces", "vertices", "faces", "cut_faces", "cut_radius_m", "faces_per_class")} | {"isolation": v["isolation"]["status"]} for k, v in written.items()}},
             "materials": {k: v["materials"] for k, v in written.items()}, "material_tables": {"impactor_residue": {"table": residue_table.name, "sha256": raw_row["sha256"], "source_url": raw_row["source_url"]}},
             "site": {"seed_face": geo["site"]["seed_face"], "patch_faces": len(geo["site"]["patch"]), "site_attempt": geo["site"]["attempt"], "inscribed_radius_m": geo["site"]["evaluation"]["inscribed_radius"] * METERS_PER_UNIT, "facing_reference_view": REFERENCE_VIEW,
                      "camera_line_view": geo["line"]["candidate"]["name"], "camera_line_rule": "first published sun-side view of the preset, by elevation above layer 1, clear of other geometry and of the host mesh at every range (anomaly_scene.line_of_sight include_host)", "view_selection": geo["line"]["rows"]},
             "resolvable_at_ranges_m": [float(r["range_m"]) for r in footprint_rows if sel["hole_d"] >= float(r["resolvable_m"])], "below_resolution_at_ranges_m": [float(r["range_m"]) for r in footprint_rows if sel["hole_d"] < float(r["resolvable_m"])],
             "scene_deviation": scene_deviation, "observability_rule": {"decision": "D-apmc5-346", "rule": "each capture's observable flag is the contrast measured in that capture, per footprint and channel"},
             "truth_access": registry["truth_access"]["register_field"], "authored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    jsonschema.validate(truth, truth_schema)
    return truth, footprints


print(f"[perforation deviation] sunshield_extent_m={model_extent:.3f} published_m={published['value']} deviation={scene_deviation['deviation_fraction']:+.4f}", flush=True)

# %% [markdown]
# ### 5.5 Build Every Scene
# Run the site, layer, root and truth steps for every selected draw and tabulate the sites, spacing, spray, spot, through-cut and isolation of each.

# %%
# Build every selected scene.
sampler.set_phase("compose")
scenes, scene_rows, isolation_all, readback_all, sources_all, selection_rows_all = {}, [], [], [], [], []
for sel in tqdm(selections, desc="scenes"):
    t0 = time.perf_counter()
    print(f"[perforation scene start] scene={sel['name']} gid={sel['gid']} hole_um={sel['hole_d'] * 1e6:.1f} spray_case={sel['spray_case']['name']}", flush=True)
    geo = compose_site(sel)
    sc = write_scene(sel, geo)
    sources = hole_sources(sel)
    truth, footprints = build_truth(sel, geo, sc, sources)
    pd.DataFrame({"r_m": geo["spot"]["rc_m"], "rise_k": geo["spot"]["rise_k"]}).to_csv(LWIR_ROOT / f"spot_profile_{sel['name']}.csv", index=False)
    scene_lib.write_json_atomic(sc["scene_root"] / "truth/simulator_truth.json", scene_lib.truth_document([truth], [], registry["truth_access"]["rule"]))
    scenes[sel["name"]] = {"sel": sel, "geo": geo, "sc": sc, "truth": truth, "footprints": footprints}
    isolation_all += sc["isolation_rows"]
    readback_all += sc["readback_rows"]
    sources_all += sources
    selection_rows_all += [{"scene": sel["name"], **row} for row in geo["line"]["rows"]]
    tc, spray, spot = geo["through_cut"], geo["spray"], geo["spot"]
    scene_rows.append({"scene": sel["name"], "band": sel["band"]["id"], "percentile": sel["percentile"], "hole_um": sel["hole_d"] * 1e6, "site_attempt": geo["site"]["attempt"], "gap_m": geo["gap_m"], "r90_mm": spray["r90_m"] * 1e3,
                       "spot_peak_k": spot["peak_rise_k"], "spot_r_tenth_mm": spot["r_tenth_m"] * 1e3, "camera_line": geo["line"]["candidate"]["name"], "elevation_deg": geo["line"]["elevation_deg"],
                       "face_to_film_normal_mm": tc["face_to_film_normal_m"] * 1e3, "face_to_film_lateral_mm": tc["face_to_film_lateral_m"] * 1e3, "film_off_line_um": tc["film_centre_off_cut_line_m"] * 1e6,
                       "readback_max_rel_error": max(r["rel_error"] for r in sc["readback_rows"]), "composed": sc["composed"]["status"], "seconds": time.perf_counter() - t0})
    print(f"[perforation scene done] scene={sel['name']} site_attempt={geo['site']['attempt']} gap_mm={geo['gap_m'] * 1e3:.2f} r90_mm={spray['r90_m'] * 1e3:.2f} spot_peak_k={spot['peak_rise_k']:.4f} line={geo['line']['candidate']['name']} elevation_deg={geo['line']['elevation_deg']:.2f} film_offset normal_mm={tc['face_to_film_normal_m'] * 1e3:.3f} lateral_mm={tc['face_to_film_lateral_m'] * 1e3:.3f} off_line_um={tc['film_centre_off_cut_line_m'] * 1e6:.3f} composed={sc['composed']['status']} seconds={scene_rows[-1]['seconds']:.1f}", flush=True)
scene_table = pd.DataFrame(scene_rows)
for name, frame in (("scenes", scene_table), ("isolation", pd.DataFrame(isolation_all)), ("hole_readback", pd.DataFrame(readback_all)), ("hole_sources", pd.DataFrame(sources_all)), ("view_selection", pd.DataFrame(selection_rows_all))):
    frame.to_csv(TABLES / f"{name}.csv", index=False)
print(f"[perforation scenes] built={len(scenes)} tables={TABLES}", flush=True)
display(scene_table)

# %% [markdown]
# ## 6. Validation Renders
# Render the healthy and damaged states with RTX path tracing from the same views, exposure, resolution and sample count, with the family preset's published Kit contract. One healthy launch on the pinned stage carries every scene's views; each scene's damaged root has its own launch.

# %% [markdown]
# ### 6.1 Capture Views & Launches
# A launch whose report passed on identical inputs is reused with a cache line; the first damaged launch runs beside the device probe.

# %%
# Build the matched views and run the captures.
sampler.set_phase("render")
CAPTURE_KEYS = ("position", "look_at", "up", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "tag", "require_semantic_classes")
# exposure is calibrated on the view the published preset itself probed, where the subject fills enough of the frame to respond
probe_view = reference_views[reference_sidecar["exposure"]["probe"]["view"]]
calibration = {"position": probe_view["position"], "look_at": probe_view["look_at"], "focal_length_mm": probe_view["focal_length_mm"], "horizontal_aperture_mm": probe_view["horizontal_aperture_mm"], "tag": f"published {probe_view['name']}"}
print(f"[perforation calibration] preset={LIGHTING_PRESET} probe_view={probe_view['name']} published_probe_medians={reference_sidecar['exposure']['probe']['median_a']:.4f},{reference_sidecar['exposure']['probe']['median_b']:.4f}", flush=True)
HEALTHY_CAPTURE_ROOT = scene_lib.compose_root(SCENES / "healthy_capture.usda", [str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {"scene": "healthy_capture", "target": TARGET, "state": "healthy", "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}"})


def view_rows(state: str, scene_names: list[str]) -> list[dict]:
    """The calibration view and every preset and view of the named scenes for one launch."""
    label = state if state == "healthy" else f"damaged__{scene_names[0]}"
    rows = [{**{k: v for k, v in calibration.items() if k in CAPTURE_KEYS}, "name": f"{label}__calibration", "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": LIGHTING_PRESET}]}]
    for scene_name in scene_names:
        for render_preset in render_presets:
            for view in scenes[scene_name]["sc"]["views"]:
                rows.append({**{k: v for k, v in view.items() if k in CAPTURE_KEYS}, "name": f"{state}__{scene_name}__{render_preset}__{view['name']}", "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": render_preset}]})
    return rows


launches = [{"launch": "healthy", "state": "healthy", "stage": HEALTHY_CAPTURE_ROOT, "rows": view_rows("healthy", list(scenes)), "digest_inputs": (HEALTHY_CAPTURE_ROOT,)}]
for scene_name, entry in scenes.items():
    sc = entry["sc"]
    scene_lib.write_json_atomic(sc["scene_root"] / "views.json", sc["views"])
    scene_lib.write_json_atomic(sc["scene_root"] / "lighting_presets.json", {"owner": "/World/Environment", "variant_set": "lighting", "presets": lighting, "rendered": render_presets})
    launches.append({"launch": f"damaged_{scene_name}", "state": "damaged", "stage": sc["damaged_root"], "rows": view_rows("damaged", [scene_name]),
                     "digest_inputs": (sc["damaged_root"], sc["camera_layer"], *(sc["layer_root"] / rec["layer"] for rec in sc["written"].values()))})
job_id, visible = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not job_id or not visible:
    raise RuntimeError("labelled renders require an active Slurm GPU allocation")
RENDER_ROOT = OUTPUT_ROOT / "renders"
RENDER_ROOT.mkdir(parents=True, exist_ok=True)
capture_reports, probe_paths = {}, {}
print(f"[perforation launches] launches={len(launches)} views={[len(l['rows']) for l in launches]} presets={render_presets}", flush=True)
for launch in tqdm(launches, desc="capture launches"):
    name, rows = launch["launch"], launch["rows"]
    views_path = RENDER_ROOT / f"views_{name}.json"
    scene_lib.write_json_atomic(views_path, rows)
    calibration_name = rows[0]["name"]
    command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(launch["stage"]), "--out-dir", str(RENDER_ROOT), "--views", str(views_path), "--width", str(model["width"]), "--height", str(model["height"]),
               "--total-spp", str(spp), "--report", str(RENDER_ROOT / f"capture_report_{name}.json"), "--contract", str(contract), "--exposure-mode", "fixed", "--exposure-calibration-view", calibration_name,
               "--png", "container", "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]), "--f-number", str(exposure["f_number"]),
               "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma",
               "--annotators", "rgb,HdrColor,distance_to_camera,normals,semantic_segmentation,instance_segmentation,instance_id_segmentation", "--semantic-types", "class",
               "--variant-settle-updates", os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8")]
    stage_digest = hashlib.sha256("".join(sha256_file(p) for p in launch["digest_inputs"]).encode() + views_path.read_bytes()).hexdigest()
    stamp, previous = RENDER_ROOT / f"capture_{name}.inputs_sha256", RENDER_ROOT / f"capture_report_{name}.json"
    if stamp.is_file() and stamp.read_text().strip() == stage_digest and previous.is_file() and json.loads(previous.read_text(encoding="utf-8")).get("status") == "MEASURED":
        capture_reports[name] = json.loads(previous.read_text(encoding="utf-8"))
        print(f"[perforation capture cache hit] launch={name} inputs_sha256={stage_digest[:12]} report={previous} age_s={file_age_s(previous):.0f} saved_s={capture_reports[name].get('elapsed_s')}", flush=True)
        continue
    print(f"[perforation capture cache miss] launch={name} inputs_sha256={stage_digest[:12]} previous_report={previous.is_file()}", flush=True)
    probe = None
    if launch["state"] == "damaged" and not probe_paths:
        probe_paths[name] = PROBE / f"gpu_probe_{name}.json"
        probe = subprocess.Popen(["jwst-gpu-preflight", "probe", "--seconds", str(PROBE_S), "--uuid", GPU_UUID, "--out", str(probe_paths[name])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f"[perforation probe start] pid={probe.pid} seconds={PROBE_S} uuid={GPU_UUID} out={probe_paths[name]}", flush=True)
    t0 = time.perf_counter()
    print(f"[perforation capture start] launch={name} stage={Path(launch['stage']).name} views={len(rows)} image={container.DEFAULT_IMAGE} log={RENDER_ROOT / f'capture_{name}.log'}", flush=True)
    step = container.run_step(command, log_path=RENDER_ROOT / f"capture_{name}.log", job_id=job_id, workdir=PACKAGE_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                              env={"DT_KIT_CONTRACT": str(contract), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=False)
    if probe is not None:
        output, _ = probe.communicate()
        print(f"[perforation probe done] returncode={probe.returncode} out={probe_paths[name]} tail={output.strip().splitlines()[-3:] if output else []}", flush=True)
    capture_reports[name] = json.loads(previous.read_text(encoding="utf-8")) if previous.is_file() else {"status": "NO_REPORT"}
    log_text = (RENDER_ROOT / f"capture_{name}.log").read_text(encoding="utf-8", errors="replace")
    # capture_suite writes its report before Kit closes and kills a close that outlives its limit; the report is then the verdict
    close_after_report = log_text.rfind("[KIT close] start") > log_text.rfind("[CAPTURE report]") >= 0
    capture_reports[name].update(step_returncode=step.returncode, kit_close_after_report=close_after_report)
    print(f"[perforation capture exit] launch={name} returncode={step.returncode} report_status={capture_reports[name].get('status')} kit_close_after_report={close_after_report}", flush=True)
    if capture_reports[name].get("status") != "MEASURED" or (step.returncode != 0 and not close_after_report):
        raise RuntimeError(f"capture did not pass: launch={name} returncode={step.returncode} status={capture_reports[name].get('status')} failure={capture_reports[name].get('failure')}")
    stamp.write_text(stage_digest + "\n", encoding="utf-8")
    print(f"[perforation capture done] launch={name} views={capture_reports[name].get('views')} peak_device_mib={capture_reports[name].get('memory_peak', {}).get('peak_device_used_mib')} elapsed_s={time.perf_counter() - t0:.1f}", flush=True)

# %% [markdown]
# ### 6.2 Capture Cost
# Tabulate the render time of every view and the elapsed time and peak memory of every launch, with the device probe's summary.

# %%
# Tabulate GPU time and memory per view and launch.
cost_rows = []
for launch in tqdm(launches, desc='anomaly_scene_perforation_v2: Tabulate GPU time and memory p', leave=False):
    report_row = capture_reports[launch["launch"]]
    for row in launch["rows"]:
        sidecar = json.loads((RENDER_ROOT / f"{row['name']}.sidecar.json").read_text(encoding="utf-8"))
        cost_rows.append({"launch": launch["launch"], "state": launch["state"], "preset": row["auxiliary_variants"][0]["selection"], "view": row["name"], "render_s": sidecar["timing"]["render_s"], "spp": sidecar.get("total_spp"),
                          "launch_elapsed_s": report_row.get("elapsed_s"), "launch_peak_device_mib": report_row.get("memory_peak", {}).get("peak_device_used_mib"), "launch_peak_process_mib": report_row.get("memory_peak", {}).get("peak_process_mib")})
cost = pd.DataFrame(cost_rows)
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
probes = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in probe_paths.items() if path.is_file()}
launch_cost = cost.groupby("launch", sort=False).agg(views=("view", "size"), render_s=("render_s", "sum"), launch_elapsed_s=("launch_elapsed_s", "first"), peak_process_mib=("launch_peak_process_mib", "first")).reset_index()
render_probe = {"job": job_id, "gpu_uuid": GPU_UUID, "counters_scope": "card-wide counters on a shared card; per-view render time and the capture's process memory are this job's cost", "budget": budget,
                "launches": launch_cost.to_dict(orient="records"), "render_s_total": float(cost.render_s.sum()), "render_s_median": float(cost.render_s.median()), "render_s_max": float(cost.render_s.max()),
                "launch_elapsed_s_total": float(launch_cost.launch_elapsed_s.astype(float).sum()), "budget_mib": float(subprocess.run(["jwst-gpu-budget", "--mib"], capture_output=True, text=True).stdout.strip() or "nan"), "device_probe": probes}
scene_lib.write_json_atomic(PROBE / "render_probe.json", render_probe)
print(f"[perforation cost] views={len(cost)} render_s total={render_probe['render_s_total']:.1f} median={render_probe['render_s_median']:.1f} max={render_probe['render_s_max']:.1f} launches_s_total={render_probe['launch_elapsed_s_total']:.1f} budget_mib={render_probe['budget_mib']}", flush=True)
display(launch_cost)

# %% [markdown]
# ## 7. RGB & Range Observability
# Measure each matched pair on both footprints per scene: the hole on layer 1's sun face, counting pixels that see through it, and the deposit on layer 2's sun face. Below resolution outranks every other state; observable means contrast above the same-prim surround of that capture (D-apmc5-346).

# %% [markdown]
# ### 7.1 Matched Pair Measurement

# %%
# Measure the render observability of both footprints in every scene.
sampler.set_phase("observability")
CHANGE_MIN = float(os.environ.get("G1_12S_RGB_CHANGE_MIN", str(1 / 255)))


def contrast_observable(measured: dict) -> bool:
    """D-apmc5-346: a footprint is observable when its pixels stand out from the same-prim surround of that capture."""
    return bool(measured["contrast_threshold"] is not None and measured["damage_pixels"] and measured["contrast_pixels"] >= measured["resolvable_threshold_px"] and measured["contrast_fraction"] >= measured["contrast_fraction_required"])


obs_rows = []
for scene_name, entry in tqdm(scenes.items(), desc="scenes"):
    truth, footprints, sc = entry["truth"], entry["footprints"], entry["sc"]
    (sc["scene_root"] / "masks").mkdir(parents=True, exist_ok=True)
    truth["observability"] = {}
    for render_preset in render_presets:
        for view in sc["views"]:
            tag = f"{scene_name}__{render_preset}__{view['name']}"
            pair = {"healthy_view": f"healthy__{tag}", "damaged_view": f"damaged__{tag}"}
            record = {"range_m": view["range_m"], "range_quantity": view["range_quantity"], "preset": render_preset, "footprints": {}, "channels": {"render_rgb": {}}}
            for name in footprints:
                measured = measure_pair(RENDER_ROOT, {**pair, "id": f"{sc['key']}__{name}__{render_preset}__{view['name']}"}, {**truth, **{k: v for k, v in footprints[name].items() if k != "meaning"}})
                shutil.copy2(RENDER_ROOT / measured["mask"], sc["scene_root"] / "masks" / measured["mask"])
                record["footprints"][name] = {**measured, "mask": f"masks/{measured['mask']}"}
                record["channels"]["render_rgb"][f"{name}_observable"] = contrast_observable(measured)
                obs_rows.append({"scene": scene_name, "channel": "render_rgb", "footprint": name, "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": measured["status"], "observable": contrast_observable(measured),
                                 "footprint_px": measured["projected_footprint_px"], "damage_pixels": measured["damage_pixels"], "contrast_pixels": measured["contrast_pixels"], "contrast_threshold": measured["contrast_threshold"],
                                 "rgb_mae_damage": measured["rgb_mae_damage"], "pixel_footprint_m": measured["pixel_footprint_m"], "through_hole_pixels": measured["through_hole_pixels"], "through_hole_classes": json.dumps(measured["through_hole_classes"])})
                print(f"[perforation observability] scene={scene_name} preset={render_preset} view={view['name']} footprint={name} range_m={view['range_m']:.4g} status={measured['status']} footprint_px={measured['projected_footprint_px']:.3g} damage_px={measured['damage_pixels']} through_px={measured['through_hole_pixels']} through_classes={measured['through_hole_classes']} contrast_px={measured['contrast_pixels']} observable={obs_rows[-1]['observable']}", flush=True)
            hole_m = record["footprints"]["hole"]
            record["site_change"] = scene_lib.site_change(RENDER_ROOT, pair["healthy_view"], pair["damaged_view"], hole_m["projected_center_px"], hole_m["projected_footprint_px"] / 2 + RESOLVABLE_PX, CHANGE_MIN)
            truth["observability"][f"{render_preset}/{view['name']}"] = record
observability = pd.DataFrame(obs_rows)
observability.to_csv(TABLES / "observability.csv", index=False)
display(observability.pivot_table(index=["scene", "view"], columns=["footprint"], values="status", aggfunc="first"))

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
jobs = [(s, p, v, e) for s in scenes for p in render_presets for v in scenes[s]["sc"]["views"] for e in EXPOSURE_STOPS]
for scene_name, render_preset, view, stops in tqdm(jobs, desc="camera model"):
    entry = scenes[scene_name]
    gid, truth, footprints = entry["sel"]["gid"], entry["truth"], entry["footprints"]
    tag = f"{scene_name}__{render_preset}__{view['name']}"
    dst = SENSOR_ROOT / f"ev{stops:+g}"
    draws = {state: sensor_model.sensor_view(RENDER_ROOT, dst, f"{state}__{tag}", cam_model, 2.0 ** stops, sensor_model.draw_seed(SEED, gid, render_preset, view["name"], state, f"ev{stops:+g}")) for state in ("healthy", "damaged")}
    channel = f"camera_ev{stops:+g}"
    record = {"exposure_s": cam_model["exposure_s"] * 2.0 ** stops, "draws": draws}
    for name in footprints:
        measured = measure_pair(dst, {"id": f"{entry['sc']['key']}__{name}__{render_preset}__{view['name']}__ev{stops:+g}", "healthy_view": f"healthy__{tag}", "damaged_view": f"damaged__{tag}"}, {**truth, **{k: v for k, v in footprints[name].items() if k != "meaning"}})
        record[f"{name}_observable"] = contrast_observable(measured)
        record[name] = {k: measured[k] for k in ("status", "damage_pixels", "contrast_pixels", "contrast_threshold", "rgb_mae_damage")}
        sensor_rows.append({"scene": scene_name, "channel": channel, "footprint": name, "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": measured["status"], "observable": record[f"{name}_observable"],
                            "contrast_pixels": measured["contrast_pixels"], "mean_signal_e": draws["damaged"]["mean_signal_e"], "saturated_fraction": draws["damaged"]["saturated_fraction"]})
    truth["observability"][f"{render_preset}/{view['name']}"]["channels"][channel] = record
    print(f"[perforation camera model] scene={scene_name} preset={render_preset} view={view['name']} ev={stops:+g} hole={record['hole']['status']}/{record['hole_observable']} deposit={record['deposit']['status']}/{record['deposit_observable']} mean_e={draws['damaged']['mean_signal_e']:.0f} sat={draws['damaged']['saturated_fraction']:.4f}", flush=True)
for scene_name, render_preset, view in tqdm([(s, p, v) for s in scenes for p in render_presets for v in scenes[s]["sc"]["views"]], desc="range channel"):
    entry = scenes[scene_name]
    tag = f"{scene_name}__{render_preset}__{view['name']}"
    ranged = sensor_model.range_pair(RENDER_ROOT, f"healthy__{tag}", f"damaged__{tag}", rng_model, host_specular, RANGE_SAMPLES, sensor_model.draw_seed(SEED, entry["sel"]["gid"], render_preset, view["name"], "range"), RANGE_DETECT_SIGMA)
    entry["truth"]["observability"][f"{render_preset}/{view['name']}"]["channels"]["range"] = ranged
    sensor_rows.append({"scene": scene_name, "channel": "range", "footprint": "boresight", "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": "measured" if ranged["valid_pairs"] else "dropout", "observable": ranged["observable"],
                        "true_delta_m": ranged["true_delta_m"], "sigma_m": ranged["sigma_m"], "snr_single_sample": ranged["snr_single_sample"]})
    print(f"[perforation range] scene={scene_name} preset={render_preset} view={view['name']} boresight_m={ranged['healthy_range_m']:.4f} true_delta_m={ranged['true_delta_m']:.3g} sigma_m={ranged['sigma_m']:.3g} snr={ranged['snr_single_sample']:.3g} valid={ranged['valid_pairs']}/{ranged['samples']} observable={ranged['observable']}", flush=True)
channel_table = pd.concat([observability, pd.DataFrame(sensor_rows)], ignore_index=True)
channel_table.to_csv(TABLES / "observability_channels.csv", index=False)
display(channel_table.pivot_table(index=["scene", "view", "footprint"], columns="channel", values="observable", aggfunc="first"))

# %% [markdown]
# ### 7.3 Healthy, Damaged & Mask
# Show each scene's family-preset captures cropped around the hole, their difference, and the hole mask (red) over the deposit mask (green). Each figure's sidecar carries the measured numbers.

# %%
# Draw the matched captures with their masks per scene.
print('[anomaly_scene_perforation_v2] Draw the matched captures with their masks per scene', flush=True)
for scene_name, entry in scenes.items():
    views, sc = entry["sc"]["views"], entry["sc"]
    (FIGURES / scene_name).mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(len(views), 4, figsize=(16, 4.2 * len(views)), squeeze=False)
    sidecar_rows = []
    for view, (ax_h, ax_d, ax_x, ax_m) in zip(views, axes, strict=True):
        record = entry["truth"]["observability"][f"{LIGHTING_PRESET}/{view['name']}"]
        tag = f"{scene_name}__{LIGHTING_PRESET}__{view['name']}"
        images = {state: np.load(RENDER_ROOT / json.loads((RENDER_ROOT / f"{state}__{tag}.sidecar.json").read_text(encoding="utf-8"))["buffers"]["rgb"]["path"])[..., :3] for state in ("healthy", "damaged")}
        hole_mask, deposit_mask = (np.load(sc["scene_root"] / record["footprints"][n]["mask"]) for n in ("hole", "deposit"))
        u, v = (int(round(c)) for c in record["footprints"]["hole"]["projected_center_px"])
        half = max(FIGURE_CROP_PX, int(record["footprints"]["deposit"]["projected_footprint_px"]))
        window = (slice(max(v - half, 0), v + half), slice(max(u - half, 0), u + half))
        difference = np.abs(images["damaged"].astype(np.float32) - images["healthy"].astype(np.float32)).max(axis=2)
        for axis, image, title in ((ax_h, images["healthy"][window], "healthy"), (ax_d, images["damaged"][window], "damaged")):
            axis.imshow(image, interpolation="nearest")
            axis.set_title(f"{view['name']} {view['range_m']:.3g} m {title}", fontsize=9)
        shown = ax_x.imshow(difference[window], cmap="magma", interpolation="nearest")
        figure.colorbar(shown, ax=ax_x, label="max channel change (RGB8)")
        ax_x.set_title("difference", fontsize=9)
        ax_m.imshow(np.stack((hole_mask[window], deposit_mask[window], np.zeros_like(hole_mask[window])), axis=-1).astype(np.float32), interpolation="nearest")
        ax_m.set_title(f"hole {record['footprints']['hole']['status']} {record['footprints']['hole']['projected_footprint_px']:.2g} px; deposit {record['footprints']['deposit']['status']}", fontsize=8)
        for axis in (ax_h, ax_d, ax_x, ax_m):
            axis.axis("off")
        sidecar_rows.append({"view": view["name"], "range_m": view["range_m"], "hole_status": record["footprints"]["hole"]["status"], "deposit_status": record["footprints"]["deposit"]["status"], "hole_px": record["footprints"]["hole"]["projected_footprint_px"],
                             "site_max_rgb8": record["site_change"]["site_max_rgb8"], "crop_window_px": [int(window[1].start), int(window[0].start), 2 * half], "difference_max": float(difference[window].max())})
    figure.suptitle(f"{scene_name}: hole {entry['sel']['hole_d'] * 1e6:.0f} um", fontsize=11)
    figure.tight_layout()
    figure.savefig(FIGURES / scene_name / "healthy_damaged_mask.png", dpi=90)
    scene_lib.write_json_atomic(FIGURES / scene_name / "healthy_damaged_mask.sidecar.json", {"rows": sidecar_rows, "preset": LIGHTING_PRESET, "scene": scene_name, "run_id": ATTEMPT_ROOT.name})
    plt.show()
    plt.close(figure)
    print(f"[perforation figure] saved {FIGURES / scene_name / 'healthy_damaged_mask.png'} rows={len(sidecar_rows)}", flush=True)

# %% [markdown]
# ## 8. LWIR Channel & Through View
# Build the LWIR scene of the healthy stage and of each damaged scene: every sunshield face takes its CP3 patch temperature, layer 2 adds the scene's re-solved hot spot around its deposit point, and every other body is an unsourced temperature. Trace the through-view rays, render the band radiance with `lwir.render`, pass it through `lwir_sensor.camera_frame` from the inspector specification v1.1, and test the thermal contrast against the NETD measured on the frame surround.

# %% [markdown]
# ### 8.1 LWIR Scene Faces
# Classify every triangle by layer and coating side, with the emittances the CP3 run recorded; each damage micro-triangle takes the temperature of the replaced host triangle beneath it.

# %%
# Build the LWIR face tables of the healthy stage and every damaged scene.
sampler.set_phase("lwir")
lwir_cfg = ls.LwirConfig.from_spec(LWIR_SPEC)
lwir_settings = ls.knobs()
render_knobs = lwir.lwir_knobs(RUN_MODE)
EPS_SUN = [spot_in["si_emittance"], spot_in["vda_emittance"], 1.0]  # slots: Si-faced layers 1-2, VDA layers 3-5, unsourced bodies
EPS_SPACE = [spot_in["vda_emittance"], spot_in["vda_emittance"], 1.0]


def lwir_faces(root: Path, entry: dict | None) -> dict:
    """Triangles, slots, sun sides and band radiance of one composed state; entry names the damaged scene, None the healthy stage."""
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
    rise = np.zeros(len(tris))
    if entry is not None:
        # CP3 holds one temperature per scene triangle, so each micro-triangle takes the temperature of the replaced host triangle beneath it
        for name, rec in entry["sc"]["written"].items():
            where = entry["sc"]["leaves"][name][1]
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
        spot, centre_uv = entry["geo"]["spot"], cells.uv(np.asarray(entry["geo"]["deposit_site"]["frame"][0])[None])[0]
        m = layer == 2
        r = np.linalg.norm(cells.uv(centroid[m]) - centre_uv, axis=1) * METERS_PER_UNIT
        rise[m] = np.interp(r, spot["rc_m"], spot["rise_k"], right=0.0)
        temp = temp + rise
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    slot = np.where(layer == 0, 2, np.where(layer <= 2, 0, 1)).astype(np.int32)
    radiance = np.where(known == 1, pf.planck_band(np.nan_to_num(temp, nan=1.0), lwir_cfg, lwir_settings["band_nodes"]), 0.0)
    return {"tris": tris * METERS_PER_UNIT, "normal": normal, "slot": slot, "sunward": (normal @ -STACK_NORMAL > 0).astype(np.int32), "known": known, "radiance": radiance, "temperature": temp, "rise": rise, "layer": layer}


def warp_mesh(f: dict) -> tuple:
    """The device mesh and per-triangle arrays lwir.render traces."""
    return (wp.Mesh(points=wp.array(f["tris"].reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device="cuda:0"), indices=wp.array(np.arange(len(f["tris"]) * 3, dtype=np.int32), dtype=wp.int32, device="cuda:0")),
            wp.array(f["normal"].astype(np.float32), dtype=wp.vec3, device="cuda:0"), wp.array(f["sunward"], dtype=wp.int32, device="cuda:0"), wp.array(f["slot"], dtype=wp.int32, device="cuda:0"))


lwir_healthy = lwir_faces(HEALTHY_CAPTURE_ROOT, None)
mesh_healthy = warp_mesh(lwir_healthy)
print(f"[perforation lwir faces] state=healthy triangles={len(lwir_healthy['tris'])} known={int(lwir_healthy['known'].sum())}", flush=True)
for scene_name, entry in tqdm(scenes.items(), desc="lwir scenes"):
    t0 = time.perf_counter()
    entry["lwir"] = lwir_faces(entry["sc"]["damaged_root"], entry)
    entry["mesh"] = warp_mesh(entry["lwir"])
    print(f"[perforation lwir faces] scene={scene_name} triangles={len(entry['lwir']['tris'])} known={int(entry['lwir']['known'].sum())} layer2_rise_max_k={entry['lwir']['rise'].max():.4f} seconds={time.perf_counter() - t0:.1f}", flush=True)
print(f"[perforation lwir camera] {ls.LwirSensor(lwir_cfg, settings=lwir_settings).describe()}", flush=True)

# %% [markdown]
# ### 8.2 Through-View Rays
# From each camera, trace rays through a grid of points strictly inside the face hole on the damaged and healthy scenes and count the first layer each meets. A ray that reaches layer 2 is a camera ray through the hole; the central ray's landing point on layer 2's face is placed against the deposit r90 and the spot profile, so the deposit and the hot spot can be judged observable through the hole by geometry before any channel is measured.

# %%
# Trace the through-view rays per scene and view.
through_rows = []
for scene_name, entry in tqdm(scenes.items(), desc="through view"):
    geo, sel = entry["geo"], entry["sel"]
    points = pf.disc_points(geo["site"]["frame"], sel["hole_d"] / 2 / METERS_PER_UNIT, THROUGH_ACROSS) * METERS_PER_UNIT
    site_point = np.asarray(geo["site"]["frame"][0])
    deposit_uv = cells.uv(np.asarray(geo["deposit_site"]["frame"][0])[None])[0]
    for view in entry["sc"]["views"]:
        origin = np.asarray(view["position"], dtype=np.float64) * METERS_PER_UNIT
        dirs = points - origin
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        origins = np.broadcast_to(origin, dirs.shape).copy()
        counts = {}
        for state, faces_l, mesh in (("damaged", entry["lwir"], entry["mesh"]), ("healthy", lwir_healthy, mesh_healthy)):
            first = lwir.render(*mesh, EPS_SUN, EPS_SPACE, faces_l["radiance"], faces_l["known"], origins, dirs, render_knobs)[1]
            layers = np.where(first >= 0, faces_l["layer"][np.clip(first, 0, None)], -1)
            counts[state] = {"layer1": int((layers == 1).sum()), "layer2": int((layers == 2).sum()), "deeper": int((layers >= 3).sum()), "other_body": int((layers == 0).sum()), "missed": int((layers < 0).sum())}
        centre_dir = (site_point - np.asarray(view["position"])) / np.linalg.norm(site_point - np.asarray(view["position"]))
        landing = pf.ray_hit(mesh_faces[L2_FACE], site_point, centre_dir, forward_only=True)
        offset_m = float(np.linalg.norm(cells.uv(landing["point"][None])[0] - deposit_uv) * METERS_PER_UNIT) if landing is not None else float("nan")
        rise_k = float(np.interp(offset_m, geo["spot"]["rc_m"], geo["spot"]["rise_k"], right=0.0)) if landing is not None else float("nan")
        row = {"scene": scene_name, "band": sel["band"]["id"], "percentile": sel["percentile"], "hole_um": sel["hole_d"] * 1e6, "view": view["name"], "range_m": view["range_m"], "rays": len(points), "through_cut": THROUGH_CUT,
               "elevation_deg": geo["line"]["elevation_deg"], **{f"damaged_{k}": v for k, v in counts["damaged"].items()}, **{f"healthy_{k}": v for k, v in counts["healthy"].items()},
               "through_fraction": (counts["damaged"]["layer2"] + counts["damaged"]["deeper"]) / len(points), "landing_offset_mm": offset_m * 1e3, "deposit_r90_mm": geo["spray"]["r90_m"] * 1e3,
               "landing_in_deposit": bool(offset_m <= geo["spray"]["r90_m"]), "spot_r_tenth_mm": geo["spot"]["r_tenth_m"] * 1e3, "spot_rise_at_landing_k": rise_k}
        through_rows.append(row)
        print(f"[perforation through view] scene={scene_name} view={view['name']} rays={len(points)} damaged={counts['damaged']} healthy={counts['healthy']} through_fraction={row['through_fraction']:.3f} landing_offset_mm={row['landing_offset_mm']:.2f} r90_mm={row['deposit_r90_mm']:.2f} in_deposit={row['landing_in_deposit']} spot_rise_at_landing_k={rise_k:.4g}", flush=True)
through_table = pd.DataFrame(through_rows)
through_table.to_csv(TABLES / "through_view.csv", index=False)
display(through_table[["scene", "view", "rays", "damaged_layer1", "damaged_layer2", "healthy_layer1", "through_fraction", "landing_offset_mm", "deposit_r90_mm", "landing_in_deposit", "spot_rise_at_landing_k"]])

# %% [markdown]
# ### 8.3 Render & Camera Frames
# Render each scene's healthy and damaged states from each inspector range with the LWIR camera's own lens and array at one ray per pixel, then supersample a block around the hole with several rays across its projected diameter and box-average to native pixels. Pass the radiance through `camera_frame` noise-free for the contrast and with noise for the frame shown and the surround NETD; every frame starts its own sensor.

# %%
# Render the LWIR frames of every scene at each inspector range.
lwir_frames, lwir_geometry = {}, {}
for scene_name, entry in tqdm(scenes.items(), desc="lwir scenes"):
    sel, geo = entry["sel"], entry["geo"]
    hole_d, spot, site_m = sel["hole_d"], geo["spot"], geo["site_m"]
    for view in [v for v in entry["sc"]["views"] if v["range_quantity"] != "diagnostic_not_inspector"]:
        position, look_at = np.asarray(view["position"]) * METERS_PER_UNIT, np.asarray(view["look_at"]) * METERS_PER_UNIT
        origins, dirs = lwir.camera_rays(position, look_at - position, UP, lwir_cfg.focal_length_m, lwir_cfg.pixel_pitch_m, lwir_cfg.width, lwir_cfg.height)
        col, row = pf.project(position, look_at, UP, site_m, lwir_cfg.focal_length_m, lwir_cfg.pixel_pitch_m, lwir_cfg.width, lwir_cfg.height)
        pixel_m = view["range_m"] * lwir_cfg.pixel_pitch_m / lwir_cfg.focal_length_m
        radius_px = max(spot["r_tenth_m"], hole_d / 2) / pixel_m + lwir_settings["psf_radius_px"] + math.ceil(lwir_cfg.defocus_blur_px(view["range_m"]) / 2) + 1
        samples = max(1, math.ceil(LWIR_RAYS_ACROSS_HOLE * pixel_m / hole_d))
        rows = np.arange(max(0, math.floor(row - radius_px)), min(lwir_cfg.height - 1, math.ceil(row + radius_px)) + 1)
        cols = np.arange(max(0, math.floor(col - radius_px)), min(lwir_cfg.width - 1, math.ceil(col + radius_px)) + 1)
        sub_o, sub_d = pf.subpixel_rays(position, look_at, UP, lwir_cfg.focal_length_m, lwir_cfg.pixel_pitch_m, lwir_cfg.width, lwir_cfg.height, rows, cols, samples)
        key = (scene_name, view["name"])
        lwir_geometry[key] = {"col": col, "row": row, "pixel_m": pixel_m, "radius_px": radius_px, "samples_per_side": samples, "block_rows": [int(rows[0]), int(rows[-1])], "block_cols": [int(cols[0]), int(cols[-1])], "block_rays": len(sub_d), "view": view}
        print(f"[perforation lwir sampling] scene={scene_name} view={view['name']} pixel_mm={pixel_m * 1e3:.3f} hole_px={hole_d / pixel_m:.4f} samples_per_side={samples} block={len(rows)}x{len(cols)} block_rays={len(sub_d)} window_radius_px={radius_px:.2f}", flush=True)
        frames = {}
        for state, f, mesh in (("healthy", lwir_healthy, mesh_healthy), ("damaged", entry["lwir"], entry["mesh"])):
            t0 = time.perf_counter()
            native = lwir.render(*mesh, EPS_SUN, EPS_SPACE, f["radiance"], f["known"], origins, dirs, render_knobs)
            block = lwir.render(*mesh, EPS_SUN, EPS_SPACE, f["radiance"], f["known"], sub_o, sub_d, render_knobs)
            radiance = native[0].reshape(lwir_cfg.height, lwir_cfg.width).copy()
            unknown = native[2].reshape(lwir_cfg.height, lwir_cfg.width).copy()
            radiance[np.ix_(rows, cols)] = block[0].reshape(len(rows), len(cols), -1).mean(axis=2)
            unknown[np.ix_(rows, cols)] = block[2].reshape(len(rows), len(cols), -1).mean(axis=2)
            block_layers = f["layer"][block[1][block[1] >= 0]]
            rendered = (radiance.ravel(), native[1], unknown.ravel())
            clean = ls.camera_frame(ls.LwirSensor(lwir_cfg, settings=lwir_settings), rendered, view["range_m"], noise=False)
            noisy = ls.camera_frame(ls.LwirSensor(lwir_cfg, settings=lwir_settings), rendered, view["range_m"], noise=True)
            frames[state] = {"clean": clean, "noisy": noisy, "first_face": native[1].reshape(lwir_cfg.height, lwir_cfg.width), "seconds": time.perf_counter() - t0, "known": f["known"], "layer": f["layer"],
                             "block_first_layer_rays": {int(k): int((block_layers == k).sum()) for k in np.unique(block_layers)}, "block_missed_rays": int((block[1] < 0).sum())}
            print(f"[perforation lwir render] scene={scene_name} view={view['name']} state={state} apparent_k {clean['apparent_k'].min():.2f} to {clean['apparent_k'].max():.2f} unknown_pixels={clean['unknown_pixels']} block_first_layer_rays={frames[state]['block_first_layer_rays']} block_missed={frames[state]['block_missed_rays']} seconds={frames[state]['seconds']:.2f}", flush=True)
        lwir_frames[key] = frames
        np.savez_compressed(LWIR_ROOT / f"lwir_{scene_name}_{view['name']}.npz", **{f"{s}_{k}": frames[s][k]["apparent_k"] for s in frames for k in ("clean", "noisy")}, **{f"{s}_unknown": frames[s]["clean"]["unknown_fraction"] for s in frames})

# %% [markdown]
# ### 8.4 Thermal Contrast Against Measured NETD
# Take the largest noise-free apparent-temperature change inside a window around the projected hole that covers the spot's tenth-rise radius, the blur kernel and the range defocus. The NETD is measured at scene temperature as the spread of the noisy minus noise-free frame over the sourced pixels of a surround annulus, because the datasheet value holds at its 300 K reference; the footprint is observable when the change exceeds the detection multiple of that NETD. The datasheet NETD through the lens is reported beside it.

# %%
# Measure the thermal contrast per scene and range.
lwir_rows = []
for (scene_name, view_name), frames in tqdm(lwir_frames.items(), desc='anomaly_scene_perforation_v2: Measure the thermal contrast p', leave=False):
    geo_l, entry = lwir_geometry[(scene_name, view_name)], scenes[scene_name]
    view, spot, hole_d = geo_l["view"], entry["geo"]["spot"], entry["sel"]["hole_d"]
    col, row, pixel_m, radius_px = geo_l["col"], geo_l["row"], geo_l["pixel_m"], geo_l["radius_px"]
    yy, xx = np.ogrid[:lwir_cfg.height, :lwir_cfg.width]
    r2 = (xx - col) ** 2 + (yy - row) ** 2
    window, annulus = r2 <= radius_px**2, (r2 > radius_px**2) & (r2 <= (radius_px + LWIR_SURROUND_PX) ** 2)
    delta = frames["damaged"]["clean"]["apparent_k"] - frames["healthy"]["clean"]["apparent_k"]
    peak = int(np.argmax(np.where(window, np.abs(delta), -1.0)))
    contrast = float(np.abs(delta).ravel()[peak])
    first = frames["damaged"]["first_face"]
    sourced = (first >= 0) & (frames["damaged"]["known"][np.clip(first, 0, None)] == 1)
    noise_pixels = sourced & annulus
    noise_k = float((frames["damaged"]["noisy"]["apparent_k"] - frames["damaged"]["clean"]["apparent_k"])[noise_pixels].std()) if noise_pixels.any() else float("nan")
    threshold = LWIR_DETECT_SIGMA * noise_k
    row_out = {"scene": scene_name, "channel": "lwir", "footprint": "hole_and_spot", "preset": "lighting_independent", "view": view_name, "range_m": view["range_m"], "pixel_footprint_m": pixel_m, "hole_px": hole_d / pixel_m, "spot_r_half_px": spot["r_half_m"] / pixel_m,
               "window_radius_px": radius_px, "projected_px": [col, row], "in_frame": bool(0 <= col < lwir_cfg.width and 0 <= row < lwir_cfg.height), "contrast_k": contrast, "signed_contrast_k": float(delta.ravel()[peak]),
               "samples_per_side": geo_l["samples_per_side"], "block_rays": geo_l["block_rays"], "damaged_block_first_layer_rays": frames["damaged"]["block_first_layer_rays"], "healthy_block_first_layer_rays": frames["healthy"]["block_first_layer_rays"],
               "surround_apparent_k_median": float(np.median(frames["damaged"]["clean"]["apparent_k"][noise_pixels])) if noise_pixels.any() else float("nan"),
               "netd_lens_k": lwir_cfg.netd_lens_k, "netd_reference_k": lwir_cfg.reference_temperature_k, "detect_sigma": LWIR_DETECT_SIGMA, "threshold_k": threshold, "measured_noise_k": noise_k, "noise_pixels": int(noise_pixels.sum()),
               "observable": bool(np.isfinite(threshold) and contrast >= threshold), "status": "measured",
               "window_first_face_layers": sorted({int(v) for v in frames["damaged"]["layer"][first[window][first[window] >= 0]]}), "window_unknown_max": float(frames["damaged"]["clean"]["unknown_fraction"][window].max()), "peak_rise_k_on_layer2": spot["peak_rise_k"]}
    lwir_rows.append(row_out)
    for preset_name in render_presets:
        entry["truth"]["observability"][f"{preset_name}/{view_name}"]["channels"]["lwir"] = {**row_out, "decision": "D-apmc5-376", "spec": str(LWIR_SPEC.relative_to(PACKAGE_ROOT)), "lighting_independent": True}
    print(f"[perforation lwir contrast] scene={scene_name} view={view_name} range_m={view['range_m']:.4g} hole_px={row_out['hole_px']:.3g} contrast_k={contrast:.5f} signed_k={row_out['signed_contrast_k']:+.5f} threshold_k={threshold:.4f} noise_k={noise_k:.4f} netd_lens_k={lwir_cfg.netd_lens_k:.4f} damaged_block_layers={row_out['damaged_block_first_layer_rays']} observable={row_out['observable']}", flush=True)
lwir_table = pd.DataFrame(lwir_rows)
lwir_table.to_csv(TABLES / "observability_lwir.csv", index=False)
channel_table = pd.concat([channel_table, lwir_table], ignore_index=True)
channel_table.to_csv(TABLES / "observability_channels.csv", index=False)
for scene_name, entry in scenes.items():
    jsonschema.validate(entry["truth"], truth_schema)
    scene_lib.write_json_atomic(entry["sc"]["scene_root"] / "truth/simulator_truth.json", scene_lib.truth_document([entry["truth"]], [], registry["truth_access"]["rule"]))
display(lwir_table[["scene", "view", "range_m", "hole_px", "contrast_k", "threshold_k", "measured_noise_k", "observable", "damaged_block_first_layer_rays"]])

# %% [markdown]
# ### 8.5 LWIR Frames
# Show each scene's healthy noise-free frame, damaged noisy frame and noise-free difference around the hole at each range, with the spot profile the damaged state carries.

# %%
# Draw the LWIR frames and spot profiles per scene.
print('[anomaly_scene_perforation_v2] Draw the LWIR frames and spot profiles per scene', flush=True)
for scene_name, entry in scenes.items():
    rows_s = [r for r in lwir_rows if r["scene"] == scene_name]
    figure, axes = plt.subplots(len(rows_s) + 1, 3, figsize=(15, 4.4 * (len(rows_s) + 1)), squeeze=False)
    lwir_sidecar = []
    for (ax_h, ax_n, ax_d), row_out in zip(axes[:-1], rows_s, strict=True):
        frames = lwir_frames[(scene_name, row_out["view"])]
        col, rw = (int(round(v)) for v in row_out["projected_px"])
        half = max(LWIR_CROP_PX, int(row_out["window_radius_px"]) * 2)
        win = (slice(max(rw - half, 0), rw + half), slice(max(col - half, 0), col + half))
        for axis, image, title in ((ax_h, frames["healthy"]["clean"]["apparent_k"], "healthy noise-free"), (ax_n, frames["damaged"]["noisy"]["apparent_k"], "damaged with noise")):
            shown = axis.imshow(image[win], cmap="inferno", interpolation="nearest")
            figure.colorbar(shown, ax=axis, label="apparent K")
            axis.set_title(f"{row_out['view']} {row_out['range_m']:.3g} m {title}", fontsize=9)
        delta = frames["damaged"]["clean"]["apparent_k"] - frames["healthy"]["clean"]["apparent_k"]
        shown = ax_d.imshow(delta[win], cmap="coolwarm", interpolation="nearest")
        figure.colorbar(shown, ax=ax_d, label="damaged minus healthy K")
        ax_d.set_title(f"contrast {row_out['contrast_k']:.4f} K vs threshold {row_out['threshold_k']:.3f} K", fontsize=9)
        lwir_sidecar.append({k: row_out[k] for k in ("view", "range_m", "contrast_k", "signed_contrast_k", "threshold_k", "measured_noise_k", "netd_lens_k", "observable", "window_radius_px")} | {"crop": [int(win[1].start), int(win[0].start), 2 * half]})
    spot = entry["geo"]["spot"]
    ax = axes[-1][0]
    ax.plot(spot["rc_m"] * 1e3, spot["rise_k"], color="#76b900")
    ax.set_xscale("log")
    ax.set_xlabel("radius on layer 2 (mm)")
    ax.set_ylabel("rise K")
    ax.set_title(f"hot spot at the scene hole: peak {spot['peak_rise_k']:.3f} K", fontsize=9)
    for axis in axes[-1][1:]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(FIGURES / scene_name / "lwir_frames.png", dpi=90)
    scene_lib.write_json_atomic(FIGURES / scene_name / "lwir_frames.sidecar.json", {"rows": lwir_sidecar, "spot": {k: v for k, v in spot.items() if k not in ("rc_m", "rise_k")}, "camera": {"lens": lwir_cfg.lens, "netd_lens_k": lwir_cfg.netd_lens_k}, "run_id": ATTEMPT_ROOT.name})
    plt.show()
    plt.close(figure)
    print(f"[perforation figure] saved {FIGURES / scene_name / 'lwir_frames.png'}", flush=True)

# %% [markdown]
# ## 9. Packaging
# Write each scene's README, `REPRODUCE.json` and manifest, then scan each scene folder for private paths. The record says why no scene is yet publishable.

# %%
# Write the README, REPRODUCE.json and manifest of every scene and scan for private paths.
sampler.set_phase("package")
inputs = [TARGET_STAGE, Path(camera_pin["file"]), residue_table, samples_path, FOOTPRINT_V11, *(CP2_ATTEMPT / "outputs/tables" / n for n in ("hole_comparison.csv", "debris_spray.csv", "debris_footprint.csv", "scenarios.csv")),
          *(cp3_tables / n for n in ("spot_inputs.csv", "inputs.csv", "spot_bracket.csv", "reference_temperatures.parquet", "scene_gaps.csv"))]


def input_kind(path: Path) -> tuple[str, dict]:
    """A REPRODUCE input: shared files by path, repository files by their path at the commit, attempt files by attempt id and sealed record, so no private path is named."""
    path = Path(path).resolve()
    digest = scene_lib.sha256_file(path)
    if path.is_relative_to("/data/shared"):
        return "shared", {"path": str(path), "sha256": digest}
    if path.is_relative_to(REPO_ROOT):
        return "repository", {"repo_path": str(path.relative_to(REPO_ROOT)), "sha256": digest}
    attempt = next((p for p in path.parents if (p / "attempt.json").is_file()), None)
    if attempt is None:
        raise RuntimeError(f"input {path} is neither shared, in the repository, nor inside an attempt")
    record = json.loads((attempt / "attempt.json").read_text(encoding="utf-8"))
    sealed = Path("/data/groups/digital_twin/records/runs") / record["study"] / record["attempt_id"]
    return "attempt", {"attempt_id": record["attempt_id"], "experiment": record.get("experiment"), "sealed_record": str(sealed), "sealed": (sealed / "seal.json").is_file(), "name": str(path.relative_to(attempt)), "sha256": digest}


typed_inputs = [input_kind(p) for p in inputs]
shared_inputs = [Path(rec["path"]) for kind, rec in typed_inputs if kind == "shared"]
repository_inputs = [rec for kind, rec in typed_inputs if kind == "repository"]
attempt_inputs = [rec for kind, rec in typed_inputs if kind == "attempt"]
print(f"[perforation inputs] shared={len(shared_inputs)} repository={len(repository_inputs)} attempt_files={len(attempt_inputs)} attempts={sorted({r['attempt_id'] for r in attempt_inputs})}", flush=True)
package_rows, leaks_all = [], {}
for scene_name, entry in tqdm(scenes.items(), desc='anomaly_scene_perforation_v2: Write the README, REPRODUCE.js', leave=False):
    sc, sel = entry["sc"], entry["sel"]
    readme = f"""# {TARGET.upper()} Anomaly Scene: {scene_name}

## Contents

- [1. Layout](#1-layout)
- [2. Truth Access](#2-truth-access)
- [3. Status](#3-status)

## 1. Layout

- **Damaged root:** `anomaly_scene.usda` sublayers {', '.join(f'`layers/{rec["layer"]}`' for rec in sc['written'].values())} and `cameras.usda` over the pinned `{scene_pin['deliverable']}/versions/{scene_pin['version']}` stage.
- **Damage subtrees:** {', '.join(f'`{rec["subtree_root"]}`' for rec in sc['written'].values())}; the only opinions outside them are `holeIndices` on their hosts (see `isolation.json`).
- **Draw:** band `{sel['band']['id']}` at the {sel['percentile']:g}th-percentile hole of {BAND_DRAWS} seeded draws (D-apmc5-386); the film hole is cut on the {THROUGH_CUT.replace('_', ' ')} through the face hole.
- **Healthy root:** `healthy_scene.usda` sublayers `cameras.usda` over the same pinned stage.
- **Truth fields:** both footprints (hole and deposit), severity band, impact energy and the distribution draw, CP2 and CP3 provenance, per-capture observability for the render, the camera model at each exposure stop, range and LWIR, and the sunshield extent deviation of the pinned stage.

## 2. Truth Access

- **Field:** `truth/simulator_truth.json` carries the label under `simulator_truth.damage_labels`, for supervision and evaluation only.

## 3. Status

- **Content:** {sc['custom']['content_label']}. Not published; publication waits for the owner's CP4 and CP5b reviews.
"""
    (sc["scene_root"] / "README.md").write_text(readme, encoding="utf-8")
    reproduce = scene_lib.reproduce_record(
        "jwst-inspect/jwst_inspect", commit,
        entry_point=f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && ROOT=$(python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} | tail -1) && sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:<n> --cpus-per-task=<c> --mem=<m> --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE={RUN_MODE},DT_CP3_ATTEMPT=<sealed sunshield_thermal_v1 attempt> sbatch/run_anomaly_scene_perforation_v2.sbatch",
        environment=f"kernel jwst-dt from the shared Miniforge; Isaac Sim container {container.DEFAULT_IMAGE}; Python {sys.version.split()[0]}", inputs=shared_inputs, run_record=f"slurm:{job_id}",
        extra={"run_mode": RUN_MODE, "attempt_id": ATTEMPT_ROOT.name, "scene": scene_name, "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")},
         "repository_inputs": repository_inputs, "attempt_inputs": attempt_inputs, "publishable": False,
         "not_publishable_because": ["test mode", "fault pack v2 test content", "CP2, CP3 and impact attempts are unsealed scratch runs", "commit not on canonical main", "CP4 and CP5b reviews pending"]})
    scene_lib.write_json_atomic(sc["scene_root"] / "REPRODUCE.json", reproduce)
    leaks = scene_lib.private_path_scan(sc["scene_root"])
    manifest = scene_lib.write_manifest(sc["scene_root"])
    leaks_all[scene_name] = leaks
    package_rows.append({"scene": scene_name, "inputs": len(reproduce["inputs"]), "private_path_files": len(leaks), "manifest_files": manifest["files"], "bytes": manifest["total_bytes"], "manifest_sha256": manifest["manifest_sha256"]})
    print(f"[perforation package] scene={scene_name} readme={sc['scene_root'] / 'README.md'} private_path_files={len(leaks)} manifest_files={manifest['files']} bytes={manifest['total_bytes']} manifest_sha256={manifest['manifest_sha256'][:12]}", flush=True)
    for name, found in leaks.items():
        print(f"[perforation private path] scene={scene_name} file={name} paths={found}", flush=True)
display(pd.DataFrame(package_rows))

# %% [markdown]
# ## 10. Results & Compute
# Summarise every scene with the numbers it measured, plot compute across phases, and name the scene, truth, layer and render paths a restart or reviewer opens first.

# %% [markdown]
# ### 10.1 Observability Summary
# One row per scene, view and channel: the hole status and flag for the render and the sheet-exposure camera model, the deposit flag, the range flag, the LWIR flag and the through-view fraction.

# %%
# Tabulate observability per band, render and channel.
summary_rows = []
for scene_name, entry in tqdm(scenes.items(), desc='anomaly_scene_perforation_v2: Tabulate observability per ban', leave=False):
    sel = entry["sel"]
    for view in entry["sc"]["views"]:
        pick = channel_table[(channel_table.scene == scene_name) & (channel_table.view == view["name"])]
        family_rows = pick[pick.preset.isin([LIGHTING_PRESET, "lighting_independent"])]

        def flag(channel: str, footprint: str):
            """The observable flag of one channel and footprint in the family preset, or None when not measured."""
            hit = family_rows[(family_rows.channel == channel) & (family_rows.footprint == footprint)]
            return None if hit.empty else bool(hit.observable.iloc[0])

        hole_row = family_rows[(family_rows.channel == "render_rgb") & (family_rows.footprint == "hole")]
        deposit_row = family_rows[(family_rows.channel == "render_rgb") & (family_rows.footprint == "deposit")]
        through = through_table[(through_table.scene == scene_name) & (through_table.view == view["name"])].iloc[0]
        summary_rows.append({"scene": scene_name, "band": sel["band"]["id"], "percentile": sel["percentile"], "hole_um": sel["hole_d"] * 1e6, "view": view["name"], "range_m": view["range_m"],
                             "rgb_hole_status": hole_row.status.iloc[0], "rgb_hole": flag("render_rgb", "hole"), "rgb_through_px": int(hole_row.through_hole_pixels.iloc[0]), "rgb_through_classes": hole_row.through_hole_classes.iloc[0], "rgb_deposit_status": deposit_row.status.iloc[0], "rgb_deposit": flag("render_rgb", "deposit"),
                             "camera_ev0_hole": flag("camera_ev+0", "hole"), "camera_ev0_deposit": flag("camera_ev+0", "deposit"), "range": flag("range", "boresight"), "lwir": flag("lwir", "hole_and_spot"),
                             "through_fraction": float(through.through_fraction), "landing_in_deposit": bool(through.landing_in_deposit)})
summary_table = pd.DataFrame(summary_rows)
summary_table.to_csv(TABLES / "observability_summary.csv", index=False)
for row in summary_table.itertuples():
    print(f"[perforation summary] scene={row.scene} view={row.view} range_m={row.range_m:.3g} hole_um={row.hole_um:.0f} rgb_hole={row.rgb_hole_status}/{row.rgb_hole} through_px={row.rgb_through_px} through_classes={row.rgb_through_classes} rgb_deposit={row.rgb_deposit_status}/{row.rgb_deposit} camera_ev0={row.camera_ev0_hole}/{row.camera_ev0_deposit} range={row.range} lwir={row.lwir} through={row.through_fraction:.3f} landing_in_deposit={row.landing_in_deposit}", flush=True)
display(summary_table)

# %% [markdown]
# ### 10.2 Compute & Run Summary
# Stop the sampler, draw compute across phases and write the run summary with the artifact paths.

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
summary = {"run_mode": RUN_MODE, "target": TARGET, "decision": "D-apmc5-386", "draws_per_band": BAND_DRAWS, "render_percentiles": RENDER_PERCENTILES, "through_cut": THROUGH_CUT, "cp2_envelope": envelope,
           "distribution": distribution.to_dict(orient="records"), "selection": selection_table.to_dict(orient="records"), "scenes": scene_table.to_dict(orient="records"), "through_view": through_table.to_dict(orient="records"),
           "observability_summary": summary_table.to_dict(orient="records"), "lwir": lwir_table.drop(columns=["projected_px"]).to_dict(orient="records"), "spot_reproduction": spot_repro, "spray_rule_check": {k: v for k, v in fp_check.items() if k != "rows"},
           "cell_check": cells.check, "scene_deviation": scene_deviation, "render_probe": str(PROBE / "render_probe.json"), "render_s_total": render_probe["render_s_total"], "launch_elapsed_s_total": render_probe["launch_elapsed_s_total"],
           "private_path_files": {k: sorted(v) for k, v in leaks_all.items()}, "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "commit": commit}
scene_lib.write_json_atomic(OUTPUT_ROOT / "run_summary.json", summary)
plt.show()
print(f"[perforation paths] scenes={[str(SCENES / s) for s in scenes]} healthy_capture={HEALTHY_CAPTURE_ROOT} renders={RENDER_ROOT} lwir={LWIR_ROOT} tables={TABLES} figures={FIGURES}", flush=True)
print(f"[anomaly_scene_perforation_v2 done] mode={RUN_MODE} scenes={len(scenes)} holes_um={[round(s['sel']['hole_d'] * 1e6, 1) for s in scenes.values()]} through_fraction_max={through_table.through_fraction.max():.3f} lwir_observable={int(lwir_table.observable.sum())}/{len(lwir_table)} elapsed_s={summary['elapsed_s']}", flush=True)
