# %% [markdown]
# # 1. C3 Segment Figure Layer
# Impose the measured flight figure change of JWST primary segment C3 on the scene's C3 segment as an isolated displacement layer, and measure whether the inspector can observe it. The figure is the post-correction minus pre-hit WSS OPD of the segment, with segment rigid-body terms removed, the strut-shadow pixels filled, and the wavefront converted to surface height along the segment normal with a sourced sign and reflection factor. The facesheet perforation is a separate lane and is not part of this layer.

# %% [markdown]
# ## Contents
# - [2. Setup & Pins](#2-setup--pins)
# - [3. Sign, Orientation & Factor Sources](#3-sign-orientation--factor-sources)
# - [4. Host Segment & Frame](#4-host-segment--frame)
# - [5. Figure Map](#5-figure-map)
# - [6. Displacement Layer](#6-displacement-layer)
# - [7. Scene Composition](#7-scene-composition)
# - [8. Validation Renders](#8-validation-renders)
# - [9. Observability](#9-observability)
# - [10. Package & Summary](#10-package--summary)

# %% [markdown]
# ## 2. Setup & Pins
# Import the libraries, resolve every knob from the environment, assert the GPU allocation and resolve the pinned scene, camera and ranges.

# %% [markdown]
# ### 2.1 Imports

# %%
# Import the libraries; each carries its role.
print('[c3_segment_figure_v1] Import the libraries; each carries its role', flush=True)
import csv  # footprint rows
import hashlib  # input digests
import json  # records and sidecars
import os  # documented run parameters
import re  # source quote search
import shutil  # mask copies
import subprocess  # git identity, device query, GPU probe
import sys  # interpreter version
import time  # stamps and elapsed time
import urllib.request  # pinned source commit lookup
from pathlib import Path  # artifact paths

import cupy as cp  # GPU arrays for the measurement
import matplotlib.pyplot as plt  # map, layer and pair figures
import numpy as np  # host bridging of USD and FITS arrays
import pandas as pd  # tables
import yaml  # configuration files
from IPython.display import display  # tables in the executed notebook
from pxr import Sdf, Usd, UsdGeom, UsdLux  # composition, readback and the sun direction
from scipy.ndimage import map_coordinates  # readback comparison against the map
from tqdm.auto import tqdm  # loop progress

from dtlib.run import file_age_s  # cache age of a reused artifact
import dtlib  # the package this notebook runs from
from dtlib import anomaly_scene as scene_lib  # pins, cameras, roots, truth and packaging
from dtlib import container  # Kit capture steps inside this allocation
from dtlib import damage_layer as dl  # displacement layer writer and isolation checks
from dtlib import damage_sources as ds  # source fetch, digest and quotes
from dtlib import fault_registry  # registry validation
from dtlib import segment_figure as sfig  # WSS difference, fill, conversion and resampling
from dtlib import sensor_model  # inspector camera noise and range channel
from dtlib import telemetry  # background compute sampler
from programs.anomaly_surface import MeshFaces, _locate, evaluate_patch, world_triangles  # host faces, barycentric location, patch check, scene triangles
from programs.anomaly_visibility import measure_pair  # matched-pair observability
from programs.segment_frame import v_frame  # scene V1, V2, V3 from the flight frame anchors
print(f"[c3fig imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} dtlib={Path(dtlib.__file__).resolve().parent}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob comes from the environment with its documented default. The WSS products, their pins and the hexagon frame come from the C3 segment-change maps attempt; the post-correction product is the first maintenance sensing inside the post-commanding window.

# %%
# Resolve the run parameters, assert the GPU and start the compute sampler.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent
STUDY, EXPERIMENT = "semantics_zones_anomalies", "c3_segment_figure_v1"
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
TARGET = os.environ.get("DT_TARGET", "jwst")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
MAPS_ATTEMPT = Path(os.environ["DT_C3FIG_MAPS_ATTEMPT"]).resolve()  # c3_segment_change maps: inputs.csv pins, summary.json hexagon, bump_fits.csv
OPD_DIR = Path(os.environ["DT_C3FIG_OPD_DIR"]).resolve()  # folder holding the pinned WSS FITS products
ASSETS_ROOT = Path(os.environ.get("DT_ASSETS_ROOT", "/data/shared/assets"))
CURRENT_CSV = ASSETS_ROOT / "CURRENT.csv"
SEGMENT = os.environ.get("DT_C3FIG_SEGMENT", "C3")
SEG_ORDER = os.environ.get("DT_C3FIG_SEG_ORDER", "A1,A2,A3,A4,A5,A6,B1,C1,B2,C2,B3,C3,B4,C4,B5,C5,B6,C6").split(",")  # HEX<seg>Z keyword order of the RESULT_PHASE header
PRE = os.environ.get("DT_C3FIG_PRE", "R2022052301-NRCA3_FP1-57.fits")  # last sensing before the hit
HIT = os.environ.get("DT_C3FIG_HIT", "R2022052701-NRCA3_FP1-0.fits")  # post-hit reference before any C3 correction (D-apmc5-441)
POST = os.environ.get("DT_C3FIG_POST", "R2023050804-NRCA3_FP1-1.fits")  # post-correction state the inspector sees, DATE-OBS 2022-07-08
POST_CHECK = os.environ.get("DT_C3FIG_POST_CHECK", "R2022062004-NRCA3_FP1-1.fits")  # second post-correction sensing for repeatability
OPD_SIGN = int(os.environ.get("DT_C3FIG_OPD_SIGN", "1"))  # +1: positive OPD is surface advanced toward the secondary (section 3 sources)
HEX_GUARD_PX = float(os.environ.get("DT_C3FIG_HEX_GUARD_PX", "0.5"))  # half a pixel inside the fitted edge, the maps attempt's unreported-pixel rule
HEX_ANGLE_STEP = float(os.environ.get("DT_C3FIG_HEX_ANGLE_STEP_DEG", "0.25"))  # support-function scan step for the scene hexagon
FRONT_MAX_DEG = float(os.environ.get("DT_C3FIG_FRONT_MAX_DEG", "30"))  # faces within this angle of +V1 form the reflective front
SAMPLES_PER_PITCH = float(os.environ.get("DT_C3FIG_SAMPLES_PER_PITCH", "2"))  # map cells per WSS pupil pixel
DISC_FRACTION = float(os.environ.get("DT_C3FIG_DISC_FRACTION", "0.98"))  # polar-ring disc radius over the patch's inscribed radius
PUPIL_ORDER = int(os.environ.get("DT_C3FIG_PUPIL_SPLINE_ORDER", "3"))  # spline order sampling the pupil map, C2 so shading slopes stay continuous across WSS pixels
BUMP_FOOTPRINT_FWHM = float(os.environ.get("DT_C3FIG_BUMP_FOOTPRINT_FWHM", "2"))  # bump footprint diameter in fitted FWHM, design assumption
LOCATE_SHRINK = float(os.environ.get("DT_C3FIG_READBACK_LOCATE_SHRINK", "1e-6"))  # relative pull toward the site when locating readback vertices on the host
GLINT_PRESET = os.environ.get("DT_C3FIG_GLINT_PRESET", "mirror_specular")  # preset whose sun places the glint views (registry confounder specular_glare)
GLINT_STEP_DEG = float(os.environ.get("DT_C3FIG_GLINT_STEP_DEG", "1"))  # cone step searched outward from the specular ray for a clear glint view
GLINT_MAX_DEG = float(os.environ.get("DT_C3FIG_GLINT_MAX_DEG", "60"))  # widest cone searched
GLINT_AZ_STEP_DEG = float(os.environ.get("DT_C3FIG_GLINT_AZ_STEP_DEG", "10"))  # azimuth step around the specular ray
SUN_PROBE_M = float(os.environ.get("DT_C3FIG_SUN_PROBE_M", "1000"))  # length of the bump-to-sun occlusion segment, beyond every scene part
RENDER_PRESETS = os.environ.get("DT_C3FIG_RENDER_PRESETS", "mirror_specular,grazing_relief" if RUN_MODE == "test" else "all")
EXPOSURE_STOPS = [float(v) for v in os.environ.get("DT_SCENES_EXPOSURE_STOPS", "-1,0,1").split(",")]  # the composer's exposure-change confounder
RANGE_SAMPLES = int(os.environ.get("DT_RANGE_SAMPLES", "1"))
RANGE_DETECT_SIGMA = float(os.environ.get("DT_RANGE_DETECT_SIGMA", "3"))
OCCLUSION_TOLERANCE_M = float(os.environ.get("DT_SCENES_OCCLUSION_TOLERANCE_M", "0.01"))
PROBE_S = float(os.environ.get("DT_SCENES_PROBE_S", "120"))
CAPTURE_HEARTBEAT_S = float(os.environ.get("DT_SCENES_CAPTURE_HEARTBEAT_S", "30"))
FIGURE_CROP_PX = int(os.environ.get("DT_SCENES_FIGURE_CROP_PX", "48"))
POLL_S = float(os.environ.get("DT_SCENES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_SCENES_EXPECTED_GPUS", "1"))
SOURCE_REPOS = {"stpsf": os.environ.get("DT_C3FIG_STPSF_REPO", "spacetelescope/stpsf"), "poppy": os.environ.get("DT_C3FIG_POPPY_REPO", "spacetelescope/poppy")}
SOURCE_BRANCH = os.environ.get("DT_C3FIG_SOURCE_BRANCH", "develop")
CHANGE_MIN = float(os.environ.get("G1_12S_RGB_CHANGE_MIN", str(1 / 255)))
if RUN_MODE not in {"full", "test"}:
    raise ValueError(f"DT_RUN_MODE must be full or test, received {RUN_MODE!r}")
if OPD_SIGN not in (1, -1):
    raise ValueError(f"DT_C3FIG_OPD_SIGN must be 1 or -1, received {OPD_SIGN}")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("geometry, capture and measurement require the notebook kernel inside a Slurm GPU allocation")
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"detected {devices} CUDA devices, expected DT_SCENES_EXPECTED_GPUS={EXPECTED_GPUS}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
GPU_UUID = smi.split(",")[0].strip()
budget = subprocess.run(["jwst-gpu-budget"], capture_output=True, text=True).stdout.strip()
print(f"[c3fig GPU] job={os.environ['SLURM_JOB_ID']} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}' budget='{' | '.join(budget.splitlines())}'", flush=True)
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
SCENES, TABLES, FIGURES, PROBE, SOURCES = (OUTPUT_ROOT / name for name in ("scenes", "tables", "figures", "probe", "sources"))
for folder in tqdm((SCENES, TABLES, FIGURES, PROBE, SOURCES / "raw"), desc='c3_segment_figure_v1: Resolve the run parameters, assert the', leave=False):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
sampler = telemetry.Sampler(interval_s=POLL_S, device_uuid=GPU_UUID).start()
sampler.set_phase("pins")
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "."], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()
print(f"[c3fig params] mode={RUN_MODE} target={TARGET} seed={SEED} attempt={ATTEMPT_ROOT.name} commit={commit} dirty={bool(dirty)} maps_attempt={MAPS_ATTEMPT.name} segment={SEGMENT} pre={PRE} hit={HIT} post={POST} post_check={POST_CHECK} opd_sign={OPD_SIGN}", flush=True)
print(f"[c3fig params] samples_per_pitch={SAMPLES_PER_PITCH} disc_fraction={DISC_FRACTION} pupil_order={PUPIL_ORDER} bump_footprint_fwhm={BUMP_FOOTPRINT_FWHM} glint_preset={GLINT_PRESET} render_presets={RENDER_PRESETS} exposure_stops={EXPOSURE_STOPS}", flush=True)

# %% [markdown]
# ### 2.3 Configuration, Pins & Camera
# Load the target configuration and fault registry, resolve the scene and inspector camera at their `versions/<version>` paths, and read the camera model and the inspector ranges.

# %%
# Resolve the configuration, pins, camera model and ranges.
sha256_file = scene_lib.sha256_file
config = scene_lib.load_target_config(PACKAGE_ROOT, TARGET)
registry = fault_registry.load(PACKAGE_ROOT / config["fault_registry"])
report = fault_registry.validate(registry, PACKAGE_ROOT)
if report["problems"]:
    raise RuntimeError(f"fault registry has {len(report['problems'])} problems: {report['problems'][:3]}")
scene_pin = scene_lib.resolve_pin(config["scene_pin"], ASSETS_ROOT, CURRENT_CSV)
camera_pin = scene_lib.resolve_pin(config["inspector_camera"], ASSETS_ROOT, CURRENT_CSV)
for pin in tqdm((scene_pin, camera_pin), desc='c3_segment_figure_v1: Resolve the configuration, pins, camer', leave=False):
    print(f"[c3fig pin] {pin['deliverable']}@{pin['version']} manifest_sha256={pin['manifest_sha256'][:12]} current={pin['current_version']} pin_is_current={pin['pin_is_current']} file_sha256={pin['file_sha256'][:12]}", flush=True)
TARGET_STAGE = Path(scene_pin["file"])
model = scene_lib.camera_model(Path(camera_pin["file"]))
ranges = scene_lib.footprint_ranges(PACKAGE_ROOT / config["footprint_table"], config["ranges"])
spec = yaml.safe_load((PACKAGE_ROOT / config["inspector_spec"]).read_text(encoding="utf-8"))
RESOLVABLE_PX = float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", str(spec["observability"]["resolvable_pixels"]["value"])))
family_id, family = scene_lib.registry_family(registry, "micrometeoroid_crater")
mapping_path = PACKAGE_ROOT / family["site_constraint"]["mapping"]
mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
layout = json.loads((PACKAGE_ROOT / family["site_constraint"]["flight_layout"]).read_text(encoding="utf-8"))
if mapping["segment"] != SEGMENT:
    raise RuntimeError(f"site constraint maps {mapping['segment']}, not {SEGMENT}")
preset = family["capture"]["lighting_preset"]
PRESET_ROOT = Path(scene_pin["versions_path"]) / "validation_renders" / preset
reference = {v["name"]: v for v in json.loads((PRESET_ROOT / "views.json").read_text(encoding="utf-8"))}[family["capture"]["reference_view"]]
reference_sidecar = json.loads((PRESET_ROOT / f"{reference['name']}.sidecar.json").read_text(encoding="utf-8"))
spp, exposure, contract = int(reference_sidecar["total_spp"]), reference_sidecar["exposure"], PRESET_ROOT / "kit_contract.json"
print(f"[c3fig camera] {model['width']}x{model['height']} focal_mm={model['focal_length_mm']} ifov_rad={model['ifov_rad']:.6g} resolvable_px={RESOLVABLE_PX} family={family_id} host={mapping['prim_path']} flight_identity_verified={mapping['flight_identity_verified']} preset={preset} reference={reference['name']} spp={spp}", flush=True)
display(pd.DataFrame([{"role": role, **{k: row[k] for k in ("quantity", "range_m", "footprint_m", "resolvable_m")}} for role, row in ranges.items()]))

# %% [markdown]
# ## 3. Sign, Orientation & Factor Sources
# Fetch the sources that fix the WSS OPD sign, the pupil orientation and the reflection factor at pinned commits, record URL, retrieval time and sha256, and quote each statement by line. The WSS-to-poppy sign equivalence is stated in stpsf code, not in an STScI product document; the truth record carries that as a residual.

# %%
# Fetch and quote the sign, orientation and reflection-factor sources.
sampler.set_phase("sources")
SOURCE_FILES = [("stpsf", "stpsf/opds.py"), ("stpsf", "stpsf/mast_wss.py"), ("poppy", "docs/sign_conventions_for_coordinates_and_phase.ipynb"), ("poppy", "poppy/dms.py")]
QUOTES = [("wss_poppy_sign", "stpsf/opds.py", r"With updated sign convention in poppy 1\.0\.0, the WSS influence function values can be used in STPSF directly", 1),
          ("poppy_positive_advanced", "docs/sign_conventions_for_coordinates_and_phase.ipynb", r"positive wavefront error corresponds to advanced phase \(and to shorter optical path length\)", 0),
          ("poppy_segment_forward", "docs/sign_conventions_for_coordinates_and_phase.ipynb", r"advancing one segment forward \(towards the secondary\) should be represented as _positive_ wavefront error", 0),
          ("poppy_bump_positive", "docs/sign_conventions_for_coordinates_and_phase.ipynb", r"A positive bump on an optic", 0),
          ("wss_entrance_pupil", "stpsf/opds.py", r'The actual OPD data is stored in "entrance pupil" orientation, looking in to JWST', 1),
          ("entrance_pupil_origin_lower", "stpsf/opds.py", r"if pupil_orientation == 'entrance_pupil':", 1),
          ("reflection_factor_two", "poppy/dms.py", r"include the factor of two due to reflection in the OPD function", 0)]


def pinned_commit(repo: str) -> dict:
    """The commit a branch names now, recorded so every source URL is pinned."""
    url = f"https://api.github.com/repos/{repo}/commits/{SOURCE_BRANCH}"
    print(f"[c3fig source] resolving {url} at {ds.utc_now()}", flush=True)
    with urllib.request.urlopen(url) as response:
        body = json.loads(response.read())
    return {"repo": repo, "branch": SOURCE_BRANCH, "sha": body["sha"], "committed": body["commit"]["committer"]["date"], "api_url": url}


def source_lines(path: Path) -> list[str]:
    """Text lines of a source file; a notebook contributes its cells' source lines in order."""
    if path.suffix == ".ipynb":
        return [line.rstrip("\n") for cell in json.loads(path.read_text(encoding="utf-8"))["cells"] for line in "".join(cell["source"]).split("\n")]
    return path.read_text(encoding="utf-8").splitlines()


commits = {name: pinned_commit(repo) for name, repo in SOURCE_REPOS.items()}
source_rows, lines_by_file = [], {}
for repo_key, relpath in tqdm(SOURCE_FILES, desc="sources"):
    url = f"https://raw.githubusercontent.com/{SOURCE_REPOS[repo_key]}/{commits[repo_key]['sha']}/{relpath}"
    row = ds.fetch(url, SOURCES / "raw" / f"{repo_key}__{relpath.replace('/', '__')}")
    source_rows.append({"id": f"{repo_key}:{relpath}", "commit": commits[repo_key]["sha"], **row})
    lines_by_file[relpath] = source_lines(Path(row["path"]))
    print(f"[c3fig source] {repo_key}:{relpath} commit={commits[repo_key]['sha'][:12]} sha256={row['sha256'][:12]} retrieved={row['retrieved_at_utc']} lines={len(lines_by_file[relpath])}", flush=True)
quotes = []
for key, relpath, pattern, extra in QUOTES:
    lines = lines_by_file[relpath]
    hits = [i for i, line in enumerate(lines) if re.search(pattern, line)]
    if not hits:
        raise RuntimeError(f"source quote {key} not found in {relpath}: {pattern}")
    i = hits[0]
    src = next(r for r in source_rows if r["id"].endswith(relpath))
    quotes.append({"key": key, "file": relpath, "line": i + 1, "quote": " ".join(line.strip() for line in lines[i:i + 1 + extra]), "url": src["url"], "sha256": src["sha256"], "retrieved_at_utc": src["retrieved_at_utc"]})
    print(f"[c3fig quote] {key} {relpath}:{i + 1} '{quotes[-1]['quote'][:160]}'", flush=True)
pd.DataFrame(source_rows).drop(columns=["path"], errors="ignore").to_csv(TABLES / "sources.csv", index=False)
pd.DataFrame(quotes).to_csv(TABLES / "quotes.csv", index=False)
SIGN_RECORD = {"opd_sign": OPD_SIGN, "rule": "WSS RESULT_PHASE OPD > 0 is an advanced wavefront, which a primary segment surface displaced toward the secondary produces; surface height along the reflective-side normal = sign * OPD / (2 cos incidence)",
               "chain": ["wss_poppy_sign", "poppy_positive_advanced", "poppy_segment_forward", "poppy_bump_positive"], "factor": "reflection_factor_two",
               "residual": "the WSS equals poppy sign link is an stpsf code statement about the WSS influence-function table; no STScI WSS product document was found that states the RESULT_PHASE sign directly",
               "alternative_sign": -OPD_SIGN}
display(pd.DataFrame(quotes)[["key", "file", "line", "quote"]])

# %% [markdown]
# ## 4. Host Segment & Frame
# Open the pinned stage, resolve the C3 host from the flight-verified site constraint, take its reflective front faces as one patch with a tangent frame along the scene's V2, and fit the scene hexagon in the V2-V3 plane for the pupil-to-segment scale and clocking.

# %%
# Open the stage, build the host patch and its frame, and fit the scene hexagon.
sampler.set_phase("host")
source_stage = Usd.Stage.Open(str(TARGET_STAGE))
METERS_PER_UNIT = float(UsdGeom.GetStageMetersPerUnit(source_stage))
UP_AXIS = str(UsdGeom.GetStageUpAxis(source_stage))
_, pm_centre, V1, V2, V3 = v_frame(source_stage, layout["frame"]["scene_anchors"])
host_prim = source_stage.GetPrimAtPath(mapping["prim_path"])
source_path = host_prim.GetParent().GetAttribute("segment:sourcePath").Get()
if not source_path or Path(source_path).name != mapping["source_name"]:
    raise RuntimeError(f"host source identity mismatch: expected {mapping['source_name']}, detected {source_path}")
faces = MeshFaces(host_prim)
front = np.flatnonzero(faces.face_normal @ V1 > np.cos(np.radians(FRONT_MAX_DEG)))
patch = {int(f) for f in front}
weights = faces.face_area[front]
centre0 = (faces.face_center[front] * weights[:, None]).sum(0) / weights.sum()
mean_normal = (faces.face_normal[front] * weights[:, None]).sum(0)
mean_normal /= np.linalg.norm(mean_normal)
# the site sits on the surface under the area centroid, with the tangent along V2 projected into the face plane
tangent = V2 - (V2 @ mean_normal) * mean_normal
tangent /= np.linalg.norm(tangent)
bitangent = np.cross(mean_normal, tangent)
plane = np.stack((tangent, bitangent), axis=1)
tri_all = np.flatnonzero(np.isin(faces.tri_face, front))
which0, w0 = _locate(np.zeros((1, 2)), (faces.tri_world[tri_all] - centre0) @ plane)
centre = np.einsum("pk,pkd->pd", w0, faces.tri_world[tri_all][which0])[0]
frame = (centre, tangent, bitangent, mean_normal)
evaluation, reason = evaluate_patch(faces, patch, frame, 0.0)
if evaluation is None:
    raise RuntimeError(f"the C3 front faces do not form a height-field disc about the site: {reason}")
loop_world = faces.weld_position[evaluation["loop"]]
loop_v = np.stack(((loop_world - centre) @ V2, (loop_world - centre) @ V3), axis=1)
scene_hex = sfig.hexagon_phi0(loop_v[:, 0], loop_v[:, 1], HEX_ANGLE_STEP)
cos_incidence = float(mean_normal @ V1)
tri_cos = faces.tri_normal[tri_all] @ V1
seg_dir = (centre - pm_centre) @ np.stack((V2, V3), axis=1)
host_record = {"prim": str(host_prim.GetPath()), "source_name": mapping["source_name"], "front_faces": len(front), "mesh_faces": len(faces.counts), "front_area_m2": float(weights.sum() * METERS_PER_UNIT**2),
               "site_world_m": (centre * METERS_PER_UNIT).tolist(), "normal_world": mean_normal.tolist(), "tangent_world": tangent.tolist(), "bitangent_world": bitangent.tolist(),
               "inscribed_radius_m": evaluation["inscribed_radius"] * METERS_PER_UNIT, "boundary_radius_max_m": float(np.linalg.norm(evaluation["loop_xy"], axis=1).max() * METERS_PER_UNIT),
               "cos_incidence_site": cos_incidence, "cos_incidence_min": float(tri_cos.min()), "cos_incidence_max": float(tri_cos.max()),
               "scene_hexagon_phi0_deg": scene_hex["phi0_deg"], "scene_apothem_m": float(np.median(scene_hex["apothems"]) * METERS_PER_UNIT), "scene_hexagon_centre_offset_v23_m": [c * METERS_PER_UNIT for c in scene_hex["centre"]],
               "segment_angle_deg_v2_to_v3": float(np.degrees(np.arctan2(seg_dir[1], seg_dir[0]))), "flight_angle_deg": layout["layout"]["rings"]["C"]["positions_deg"][SEGMENT], "V1": V1.tolist(), "V2": V2.tolist(), "V3": V3.tolist()}
if cos_incidence <= 0:
    raise RuntimeError(f"the C3 front normal points away from the secondary: normal.V1={cos_incidence}")
print(f"[c3fig host] prim={host_record['prim']} front_faces={len(front)}/{len(faces.counts)} area_m2={host_record['front_area_m2']:.4f} inscribed_m={host_record['inscribed_radius_m']:.4f} boundary_max_m={host_record['boundary_radius_max_m']:.4f} cos_incidence={cos_incidence:.5f} ({host_record['cos_incidence_min']:.5f}..{host_record['cos_incidence_max']:.5f})", flush=True)
print(f"[c3fig host] scene hexagon phi0={scene_hex['phi0_deg']:.2f} deg apothem_m={host_record['scene_apothem_m']:.4f} centre_offset_m={np.round(host_record['scene_hexagon_centre_offset_v23_m'], 5).tolist()} segment angle={host_record['segment_angle_deg_v2_to_v3']:.2f} deg flight={host_record['flight_angle_deg']} deg", flush=True)

# %% [markdown]
# ## 5. Figure Map
# Build the segment's figure change in the WSS pupil frame, fill the strut shadow, convert to surface height and resample it onto the host's tangent frame.

# %% [markdown]
# ### 5.1 Pinned WSS Products
# Check every WSS product against the sha256 the maps attempt recorded at download and require one pupil mask across them.

# %%
# Load the WSS products after their digests are checked.
sampler.set_phase("map")
pins = pd.read_csv(MAPS_ATTEMPT / "inputs.csv").set_index("file")
summary_path, bumps_path = MAPS_ATTEMPT / "summary.json", MAPS_ATTEMPT / "bump_fits.csv"
summary = json.loads(summary_path.read_text(encoding="utf-8"))
bumps = pd.read_csv(bumps_path).set_index("pair")
roles = {"pre": PRE, "hit": HIT, "post": POST, "post_check": POST_CHECK}
opd, wss_inputs = {}, []
for role, name in tqdm(roles.items(), desc="WSS products"):
    digest = sha256_file(OPD_DIR / name)
    if digest != pins.loc[name, "sha256"]:
        raise RuntimeError(f"{name}: sha256 {digest} differs from the maps attempt pin {pins.loc[name, 'sha256']}")
    opd[role] = sfig.load_opd(OPD_DIR / name, SEG_ORDER, SEGMENT)
    wss_inputs.append({"role": role, "file": name, "url": pins.loc[name, "url"], "sha256": digest, "retrieved_at_utc": pins.loc[name, "retrieved_at_utc"], "date_obs": opd[role]["date_obs"], "op_type": opd[role]["op_type"]})
    print(f"[c3fig WSS] role={role} file={name} date_obs={opd[role]['date_obs']} op_type={opd[role]['op_type']} sha256={digest[:12]} units={opd[role]['units']!r}", flush=True)
mask, label = opd["pre"]["mask"], opd["pre"]["label"]
if any(not np.array_equal(opd[r]["mask"], mask) for r in roles):
    raise RuntimeError("PUPIL_MASK differs between the WSS products")
if summary["label"] != label or summary["segment"] != SEGMENT:
    raise RuntimeError(f"maps summary names {summary['segment']} label {summary['label']}, this run {SEGMENT} label {label}")
display(pd.DataFrame(wss_inputs))

# %% [markdown]
# ### 5.2 Segment Difference & Rigid Body
# Difference each later state against the pre-hit sensing over the segment's reported pixels and remove piston and the two slopes, which are the segment's rigid pose rather than its figure.

# %%
# Difference the states and remove the rigid-body terms.
hexd = summary["hexagon"]
PITCH_M = float(summary["pitch_m"])
cx, cy = hexd["centre_px"]
sel = mask == label
inside = sfig.hexagon_inside(mask.shape, (cx, cy), hexd["edge_normal_phi0_deg"], hexd["apothem_px"], HEX_GUARD_PX)
region, hidden = inside | sel, inside & ~sel
gy, gx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
x_m, y_m = (gx - cx) * PITCH_M, (gy - cy) * PITCH_M
diffs, rigid_rows = {}, []
for role in tqdm(("hit", "post", "post_check"), desc='c3_segment_figure_v1: Difference the states and remove the r', leave=False):
    d = opd[role]["opd_m"] - opd["pre"]["opd_m"]
    coeffs, resid = sfig.rigid_fit(x_m[sel], y_m[sel], d[sel])
    img = np.full(mask.shape, np.nan)
    img[sel] = resid
    diffs[role] = img
    rigid_rows.append({"role": role, "pair": f"{roles[role]}-{PRE}", "piston_nm": coeffs[0] * 1e9, "slope_v2_nrad": coeffs[1] * 1e9, "slope_v3_nrad": coeffs[2] * 1e9, "rms_before_nm": float(np.sqrt(np.mean((d[sel] - d[sel].mean()) ** 2))) * 1e9,
                       "rms_figure_nm": float(np.sqrt(np.mean(resid**2))) * 1e9, "pv_figure_nm": float(np.ptp(resid)) * 1e9})
    print(f"[c3fig difference] {role}: piston={coeffs[0] * 1e9:.1f} nm slopes=({coeffs[1] * 1e9:.1f},{coeffs[2] * 1e9:.1f}) nrad figure rms={rigid_rows[-1]['rms_figure_nm']:.1f} nm pv={rigid_rows[-1]['pv_figure_nm']:.1f} nm wavefront", flush=True)
repeat = float(np.sqrt(np.nanmean((diffs["post"] - diffs["post_check"])[sel] ** 2))) * 1e9
print(f"[c3fig difference] post vs post_check figure rms difference={repeat:.1f} nm wavefront; maps-attempt sensing noise={summary['noise_nm']:.1f} nm; reported={sel.sum()} hexagon={inside.sum()} unreported={hidden.sum()} ({hidden.sum() / inside.sum():.3f})", flush=True)
display(pd.DataFrame(rigid_rows))

# %% [markdown]
# ### 5.3 Strut-Shadow Fill
# Fill the unreported pixels inside the fitted hexagon, the strut shadow and edge losses, with the discrete biharmonic surface of the reported figure, which keeps value and slope continuous into the gap; the Clough-Tocher interpolant is the comparison fill, and their disagreement is the fill uncertainty the truth carries. The filled figure is then made pose-free over the whole hexagon.

# %%
# Fill the strut shadow and compare the two fills.
fills, fill_rows = {}, []
for role, img in tqdm(diffs.items(), desc='c3_segment_figure_v1: Fill the strut shadow and compare the ', leave=False):
    known = sel.copy()
    bh = sfig.biharmonic_fill(np.nan_to_num(img), known, region)
    ct = sfig.clough_tocher_fill(np.nan_to_num(img), known, region)
    coeffs, flat = sfig.rigid_fit(x_m[region], y_m[region], bh[region])
    full = np.full(mask.shape, np.nan)
    full[region] = flat
    fills[role] = full
    gap = (bh - ct)[hidden]
    gap = gap[np.isfinite(gap)]
    fill_rows.append({"role": role, "fill": "biharmonic", "comparison": "clough_tocher", "hidden_px": int(hidden.sum()), "comparison_finite_px": int(gap.size), "fill_diff_rms_nm": float(np.sqrt(np.mean(gap**2))) * 1e9,
                      "fill_diff_max_nm": float(np.abs(gap).max()) * 1e9, "hidden_figure_max_nm": float(np.abs(bh[hidden]).max()) * 1e9, "repose_piston_nm": coeffs[0] * 1e9, "repose_slope_v2_nrad": coeffs[1] * 1e9, "repose_slope_v3_nrad": coeffs[2] * 1e9,
                      "bump_volume_frac_unreported": float(bumps.loc[f"{'hit-pre' if role == 'hit' else 'post-pre'}:{roles[role]}", "bump_volume_frac_unreported"])})
    print(f"[c3fig fill] {role}: hidden={hidden.sum()} px biharmonic vs Clough-Tocher rms={fill_rows[-1]['fill_diff_rms_nm']:.1f} max={fill_rows[-1]['fill_diff_max_nm']:.1f} nm wavefront over {gap.size} px; bump volume unreported={fill_rows[-1]['bump_volume_frac_unreported']:.3f}", flush=True)
display(pd.DataFrame(fill_rows))

# %% [markdown]
# ### 5.4 Wavefront To Surface
# Convert the filled post-correction figure to surface height along the reflective-side normal, h = sign * OPD / (2 cos incidence), with the sign and factor of section 3 and the incidence of the host's mean front normal on V1.

# %%
# Convert to surface height and fix the bump centre in the segment frame.
surface = {role: OPD_SIGN * img / (2 * cos_incidence) for role, img in fills.items()}
bump = bumps.loc[f"post-pre:{POST}"]
wss_apothem_m = float(np.median(hexd["apothem_px"])) * PITCH_M
EDGE_SCALE = wss_apothem_m / host_record["scene_apothem_m"]
clocking_deg = float((scene_hex["phi0_deg"] - hexd["edge_normal_phi0_deg"] + 30) % 60 - 30)
off2, off3 = host_record["scene_hexagon_centre_offset_v23_m"]
bump_p2, bump_p3 = (bump["x_px"] - cx) * PITCH_M, (bump["y_px"] - cy) * PITCH_M
bump_u, bump_v = sfig.pupil_to_tangent(tangent, bitangent, V2, V3, bump_p2 + EDGE_SCALE * off2, bump_p3 + EDGE_SCALE * off3, EDGE_SCALE)
bump_which, bump_w = _locate(np.array([[bump_u, bump_v]]) / METERS_PER_UNIT, evaluation["tri_xy"])
bump_world = np.einsum("pk,pkd->pd", bump_w, faces.tri_world[evaluation["triangles"]][bump_which])[0]
bump_normal = faces.tri_normal[evaluation["triangles"][bump_which[0]]]
post_surface = surface["post"][region]
slope_v3, slope_v2 = np.gradient(np.where(region, surface["post"], np.nan), PITCH_M)
slope_mag = np.hypot(slope_v2, slope_v3)
map_record = {"post": POST, "pre": PRE, "hit_reference": HIT, "surface_rms_nm": float(np.sqrt(np.mean(post_surface**2))) * 1e9, "surface_pv_nm": float(np.ptp(post_surface)) * 1e9,
              "surface_max_nm": float(post_surface.max()) * 1e9, "surface_min_nm": float(post_surface.min()) * 1e9, "slope_max_urad": float(np.nanmax(slope_mag)) * 1e6, "slope_p99_urad": float(np.nanpercentile(slope_mag, 99)) * 1e6,
              "bump_fit": {"amp_wavefront_nm": float(bump["amp_nm"]), "amp_surface_nm": float(bump["amp_nm"]) * OPD_SIGN / (2 * cos_incidence), "sigma_wss_m": float(bump["sigma_m"]), "sigma_scene_m": float(bump["sigma_m"]) / EDGE_SCALE,
                           "fwhm_scene_m": float(bump["fwhm_m"]) / EDGE_SCALE, "centre_r_wss_m": float(bump["pos_r_m"]), "centre_radial_wss_m": float(bump["pos_radial_m"]), "centre_tangential_wss_m": float(bump["pos_tangential_m"]),
                           "centre_tangent_plane_m": [bump_u, bump_v], "centre_world_m": (bump_world * METERS_PER_UNIT).tolist()},
              "edge_scale_wss_over_scene": EDGE_SCALE, "wss_apothem_m": wss_apothem_m, "clocking_scene_minus_wss_deg": clocking_deg, "pitch_m": PITCH_M, "opd_sign": OPD_SIGN, "cos_incidence": cos_incidence}
print(f"[c3fig surface] post figure rms={map_record['surface_rms_nm']:.1f} nm pv={map_record['surface_pv_nm']:.1f} nm range=({map_record['surface_min_nm']:.0f},{map_record['surface_max_nm']:.0f}) nm slope max={map_record['slope_max_urad']:.2f} p99={map_record['slope_p99_urad']:.2f} urad", flush=True)
print(f"[c3fig frame] edge_scale={EDGE_SCALE:.4f} (WSS apothem {wss_apothem_m:.4f} m, scene {host_record['scene_apothem_m']:.4f} m) clocking residual={clocking_deg:+.2f} deg bump surface amp={map_record['bump_fit']['amp_surface_nm']:.0f} nm sigma_scene={map_record['bump_fit']['sigma_scene_m']:.3f} m centre tangent=({bump_u:+.4f},{bump_v:+.4f}) m world={np.round(bump_world * METERS_PER_UNIT, 4).tolist()}", flush=True)

# %% [markdown]
# ### 5.5 Map Figures
# Show the raw post-pre difference with its unreported pixels, the filled figure, the fill disagreement under the strut shadow, the surface height and its slope magnitude, in the pupil frame with +V2 right and +V3 up.

# %%
# Draw the figure maps with their sidecar.
print('[c3_segment_figure_v1] Draw the figure maps with their sidecar', flush=True)
figure, axes = plt.subplots(1, 5, figsize=(24, 4.8))
box = (slice(int(cy - 30), int(cy + 31)), slice(int(cx - 30), int(cx + 31)))
extent = [(box[1].start - cx) * PITCH_M, (box[1].stop - cx) * PITCH_M, (box[0].start - cy) * PITCH_M, (box[0].stop - cy) * PITCH_M]
bh_ct = np.where(hidden, sfig.biharmonic_fill(np.nan_to_num(diffs["post"]), sel, region) - sfig.clough_tocher_fill(np.nan_to_num(diffs["post"]), sel, region), np.nan)
panels = ((diffs["post"] * 1e9, "post - pre, rigid removed (nm WFE)", "RdBu_r"), (fills["post"] * 1e9, "filled, pose-free (nm WFE)", "RdBu_r"), (bh_ct * 1e9, "fill disagreement under shadow (nm WFE)", "PuOr"),
          (surface["post"] * 1e9, "surface height (nm)", "RdBu_r"), (slope_mag * 1e6, "surface slope (urad)", "magma"))
for axis, (image, title, cmap) in zip(axes, panels, strict=True):
    shown = axis.imshow(image[box], origin="lower", extent=extent, cmap=cmap)
    axis.contour(np.linspace(extent[0], extent[1], box[1].stop - box[1].start), np.linspace(extent[2], extent[3], box[0].stop - box[0].start), hidden[box].astype(float), levels=[0.5], colors="k", linewidths=0.6)
    axis.plot((bump["x_px"] - cx) * PITCH_M, (bump["y_px"] - cy) * PITCH_M, "m+", ms=10)
    axis.set_title(title, fontsize=9)
    axis.set_xlabel("V2 offset (m)")
    figure.colorbar(shown, ax=axis, shrink=0.8)
axes[0].set_ylabel("V3 offset (m)")
figure.suptitle(f"JWST {SEGMENT} figure change {POST} minus {PRE} in the entrance-pupil frame (black: unreported pixels; magenta: fitted bump centre)", fontsize=10)
figure.tight_layout()
figure.savefig(FIGURES / "c3_figure_map.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "c3_figure_map.sidecar.json", {"map": map_record, "fill": fill_rows, "rigid": rigid_rows, "post_repeat_rms_nm": repeat, "noise_nm": summary["noise_nm"], "run_id": ATTEMPT_ROOT.name})
plt.show()
print(f"[c3fig figure] saved {FIGURES / 'c3_figure_map.png'}", flush=True)

# %% [markdown]
# ## 6. Displacement Layer
# Resample the surface figure onto a square map in the host's tangent frame that spans the whole front patch, write it as an isolated damage layer whose edge rule carries the map to the patch boundary, and read the patch back against the map.

# %% [markdown]
# ### 6.1 Tangent-Frame Map

# %%
# Resample the pupil surface map onto the host's tangent frame.
print("[c3_segment_figure_v1] Resample the pupil surface map onto the host's tangent frame", flush=True)
sampler.set_phase("layer")
CELL_M = PITCH_M / SAMPLES_PER_PITCH
half_m = host_record["boundary_radius_max_m"] + 2 * CELL_M
nb = 2 * int(np.ceil(half_m / CELL_M)) + 1
axis_m = (np.arange(nb) - nb // 2) * CELL_M
U, Vg = np.meshgrid(axis_m, axis_m, indexing="ij")
p2, p3 = sfig.tangent_to_pupil(tangent, bitangent, V2, V3, U, Vg, EDGE_SCALE)
height = sfig.sample_pupil(sfig.extend_nearest(np.nan_to_num(surface["post"]), region), (cx, cy), PITCH_M, p2 - EDGE_SCALE * off2, p3 - EDGE_SCALE * off3, PUPIL_ORDER)
key = f"{SEGMENT}FIG"
field = dl.DamageField(case=f"{SEGMENT}_flight_figure__{Path(POST).stem}", height_m=height, cell_m=CELL_M, extent_m=DISC_FRACTION * host_record["inscribed_radius_m"], layer_class=np.zeros((nb, nb), dtype=np.int64),
                       rule="flight WSS post-correction minus pre-hit figure, rigid body removed, strut shadow filled biharmonically, surface = sign * OPD / (2 cos incidence), resampled by spline in the V2-V3 frame",
                       metrics=map_record, provenance={"maps_attempt": MAPS_ATTEMPT.name, "summary_sha256": sha256_file(summary_path), "bump_fits_sha256": sha256_file(bumps_path), "wss_inputs": wss_inputs})
print(f"[c3fig map] cells={nb}x{nb} cell_m={CELL_M:.5f} half_m={half_m:.4f} disc_m={field.extent_m:.4f} height range=({height.min() * 1e9:.0f},{height.max() * 1e9:.0f}) nm", flush=True)

# %% [markdown]
# ### 6.2 Layer & Isolation

# %%
# Write the displacement layer and check its isolation.
print('[c3_segment_figure_v1] Write the displacement layer and check its isolation', flush=True)
scene_name = f"{TARGET}_c3_segment_figure"
SCENE_ROOT = SCENES / scene_name
LAYER_ROOT = SCENE_ROOT / "layers"
written = dl.write_damage_layer(LAYER_ROOT / f"figure_{key}.usda", TARGET_STAGE, field, faces, frame, patch, evaluation, key, "segment_figure", {}, None, None,
                                custom_data={"content_label": "C3 flight figure change, test content", "post": POST, "pre": PRE, "opd_sign": OPD_SIGN}, subtree_name=f"Figure_{key}", edge_rule="map_to_boundary")
isolation = dl.layer_isolation(LAYER_ROOT / written["layer"], written["subtree_root"], written["host_prim"])
scene_lib.write_json_atomic(LAYER_ROOT / f"isolation_{key}.json", isolation)
print(f"[c3fig layer] status={isolation['status']} subtree={written['subtree_root']} vertices={written['vertices']} faces={written['faces']} spacing_m={written['vertex_spacing_m']:.4g} max_disp_m={written['max_displacement_m']:.3g} min_disp_m={written['min_displacement_m']:.3g} rim_step_max_m={written['ramp']['rim_step_max_m']:.3g} float32_step_m={written['float32_step_at_local_extent_m']:.3g}", flush=True)
if isolation["status"] != "PASS":
    raise RuntimeError(f"figure layer carries opinions outside its subtree: {isolation['violations'][:3]}")

# %% [markdown]
# ### 6.3 Readback Against The Map
# Read the composed patch back and compare each vertex's height above the host surface and its authored normal tilt with the map, so the sub-micrometre relief is shown to survive float32 authoring.

# %%
# Compare the composed patch with the map.
print('[c3_segment_figure_v1] Compare the composed patch with the map', flush=True)
session = Sdf.Layer.CreateAnonymous("c3fig_readback")
session.subLayerPaths = [str(LAYER_ROOT / written["layer"]), str(TARGET_STAGE)]
readback = Usd.Stage.Open(session)
patch_prim = readback.GetPrimAtPath(written["patch_prim"])
mesh = UsdGeom.Mesh(patch_prim)
pw = (np.c_[np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64), np.ones(written["vertices"])] @ np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(patch_prim)))[:, :3]
rel = pw - centre
uv = rel @ plane
# float32 points put the boundary ring a few float32 steps outside the host polygon, so the host is located a relative hair inside
which_rb, w_rb = _locate(uv * (1 - LOCATE_SHRINK), evaluation["tri_xy"])
host_surface = np.einsum("pk,pkd->pd", w_rb, faces.tri_world[evaluation["triangles"]][which_rb])
measured_h = (pw - host_surface) @ mean_normal * METERS_PER_UNIT
expected_h = map_coordinates(height, np.stack((uv[:, 0] * METERS_PER_UNIT / CELL_M + nb // 2, uv[:, 1] * METERS_PER_UNIT / CELL_M + nb // 2)), order=1, mode="nearest")
# authored normals are face-varying in the patch's parent orientation; the host's own interpolated normal at each corner is the untilted reference
corner_point = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
patch_matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(patch_prim))[:3, :3]
authored = np.asarray(mesh.GetNormalsAttr().Get(), dtype=np.float64) @ patch_matrix
authored /= np.linalg.norm(authored, axis=1, keepdims=True)
host_normals = np.asarray(UsdGeom.Mesh(host_prim).GetNormalsAttr().Get(), dtype=np.float64)[faces.tri_corner[evaluation["triangles"]][which_rb]] @ np.linalg.inv(faces.matrix[:3, :3]).T
smooth_rb = np.einsum("pk,pkd->pd", w_rb, host_normals)
smooth_rb /= np.linalg.norm(smooth_rb, axis=1, keepdims=True)
tilt_vec = authored - smooth_rb[corner_point]
slope_u, slope_v = np.gradient(height, CELL_M, CELL_M)
coords_c = np.stack((uv[corner_point, 0] * METERS_PER_UNIT / CELL_M + nb // 2, uv[corner_point, 1] * METERS_PER_UNIT / CELL_M + nb // 2))
slope_err = np.hypot(-(tilt_vec @ tangent) - map_coordinates(slope_u, coords_c, order=1, mode="nearest"), -(tilt_vec @ bitangent) - map_coordinates(slope_v, coords_c, order=1, mode="nearest"))
readback_record = {"height_error_max_m": float(np.abs(measured_h - expected_h).max()), "height_error_rms_m": float(np.sqrt(np.mean((measured_h - expected_h) ** 2))), "float32_step_m": written["float32_step_at_local_extent_m"],
                   "height_readback_range_m": [float(measured_h.min()), float(measured_h.max())], "authored_tilt_max_urad": float(np.linalg.norm(tilt_vec, axis=1).max()) * 1e6, "slope_error_max_urad": float(slope_err.max()) * 1e6,
                   "slope_error_rms_urad": float(np.sqrt(np.mean(slope_err**2))) * 1e6, "host_normal_spread_deg": float(np.degrees(np.arccos(np.clip(faces.tri_normal[tri_all] @ mean_normal, -1, 1))).max())}
print(f"[c3fig readback] height error max={readback_record['height_error_max_m']:.3g} m rms={readback_record['height_error_rms_m']:.3g} m (float32 step {written['float32_step_at_local_extent_m']:.3g} m) range=({measured_h.min() * 1e9:.0f},{measured_h.max() * 1e9:.0f}) nm; authored tilt max={readback_record['authored_tilt_max_urad']:.2f} urad slope error max={readback_record['slope_error_max_urad']:.3f} rms={readback_record['slope_error_rms_urad']:.3f} urad", flush=True)

# %% [markdown]
# ## 7. Scene Composition
# Place the close-up and survey presets on the line from the bump centre toward the family's published reference camera, add glint views on the specular reflection of the glare preset's sun about the bump normal at the same ranges, test every line of sight, and compose the healthy and figure roots.

# %%
# Build the camera presets including the glint views and check line of sight.
sampler.set_phase("compose")
site_m = bump_world * METERS_PER_UNIT
facing = np.asarray(reference["position"], dtype=np.float64) * METERS_PER_UNIT
views = scene_lib.camera_presets(site_m, facing, ranges, model, preset, METERS_PER_UNIT, config["require_semantic_classes"])
light_stage = Usd.Stage.Open(str(TARGET_STAGE))
# variant switches go to the session layer so the cached pinned layer the roots sublayer is never edited
light_stage.SetEditTarget(Usd.EditTarget(light_stage.GetSessionLayer()))
lighting_set = light_stage.GetPrimAtPath("/World/Environment").GetVariantSets().GetVariantSet("lighting")
suns = {}
for name in lighting_set.GetVariantNames():
    lighting_set.SetVariantSelection(name)
    sun = next(p for p in Usd.PrimRange(light_stage.GetPrimAtPath("/World/Environment")) if p.IsA(UsdLux.DistantLight))
    m = np.asarray(UsdGeom.Xformable(sun).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    travel = -m[2, :3] / np.linalg.norm(m[2, :3])
    reflected = travel - 2 * (travel @ bump_normal) * bump_normal
    suns[name] = {"travel": travel.tolist(), "reflected": reflected.tolist(), "lit_front": bool(travel @ bump_normal < 0), "angle_deg": float(sun.GetAttribute("inputs:angle").Get())}
    print(f"[c3fig sun] preset={name} travel={np.round(travel, 4).tolist()} lit_front={suns[name]['lit_front']} reflected={np.round(reflected, 4).tolist()} angle_deg={suns[name]['angle_deg']}", flush=True)
if not suns[GLINT_PRESET]["lit_front"]:
    raise RuntimeError(f"the {GLINT_PRESET} sun does not light the C3 front, so no glint view exists")
scene_triangles, prims_per_triangle = [], []
for prim in [p for p in source_stage.Traverse() if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible]:
    block = world_triangles(prim)
    scene_triangles.append(block)
    prims_per_triangle.extend([str(prim.GetPath())] * len(block))
scene_triangles, prims_per_triangle = np.concatenate(scene_triangles), np.asarray(prims_per_triangle, dtype=object)
# the sun must reach the bump for any glint; the test segment runs from far along the incoming direction to the site
sun_probe = {"name": "sun", "position": ((site_m - np.asarray(suns[GLINT_PRESET]["travel"]) * SUN_PROBE_M) / METERS_PER_UNIT).tolist()}
sun_sight = scene_lib.line_of_sight(scene_triangles, prims_per_triangle, site_m, written["host_prim"], [sun_probe], METERS_PER_UNIT, OCCLUSION_TOLERANCE_M)["sun"]
print(f"[c3fig glint] {GLINT_PRESET} sun reaches the bump={sun_sight['clear']} blocker={sun_sight.get('blocker_prim')}", flush=True)
reflected = np.asarray(suns[GLINT_PRESET]["reflected"])
axis_a = np.cross(reflected, V3 if abs(reflected @ V3) < 0.9 else V2)
axis_a /= np.linalg.norm(axis_a)
axis_b = np.cross(reflected, axis_a)
offsets = [(0.0, 0.0)] + [(float(a), float(p)) for a in np.arange(GLINT_STEP_DEG, GLINT_MAX_DEG + GLINT_STEP_DEG / 2, GLINT_STEP_DEG) for p in np.arange(0.0, 360.0, GLINT_AZ_STEP_DEG)]
glint_rows = []
for role, row in tqdm(ranges.items(), desc='c3_segment_figure_v1: Build the camera presets including the', leave=False):
    candidates = []
    for alpha, phi in offsets:
        direction = np.cos(np.radians(alpha)) * reflected + np.sin(np.radians(alpha)) * (np.cos(np.radians(phi)) * axis_a + np.sin(np.radians(phi)) * axis_b)
        if direction @ bump_normal > 0:
            candidates.append({"name": f"c{len(candidates)}", "position": ((site_m + direction * row["range_m"]) / METERS_PER_UNIT).tolist(), "alpha_deg": alpha, "phi_deg": phi})
    clear = scene_lib.line_of_sight(scene_triangles, prims_per_triangle, site_m, written["host_prim"], candidates, METERS_PER_UNIT, OCCLUSION_TOLERANCE_M)
    exact = clear[candidates[0]["name"]] if candidates and candidates[0]["alpha_deg"] == 0.0 else {"clear": False, "blocker_prim": "behind the segment"}
    chosen = next((c for c in candidates if clear[c["name"]]["clear"]), None)
    glint_rows.append({"role": role, "range_m": row["range_m"], "exact_clear": exact["clear"], "exact_blocker": exact.get("blocker_prim"), "candidates": len(candidates),
                       "chosen_offset_deg": chosen["alpha_deg"] if chosen else None, "chosen_azimuth_deg": chosen["phi_deg"] if chosen else None})
    print(f"[c3fig glint] role={role} range_m={row['range_m']} exact specular clear={exact['clear']} blocker={exact.get('blocker_prim')} candidates={len(candidates)} nearest clear offset_deg={glint_rows[-1]['chosen_offset_deg']} azimuth_deg={glint_rows[-1]['chosen_azimuth_deg']}", flush=True)
    if chosen is None:
        print(f"[c3fig glint] role={role}: no clear direction within {GLINT_MAX_DEG} deg of the specular ray; no glint view at this range", flush=True)
        continue
    views.append({**scene_lib.look_at_view(f"glint_{role}", chosen["position"], site_m / METERS_PER_UNIT, model, GLINT_PRESET, f"glint_{role}@{row['quantity']}+{chosen['alpha_deg']:g}deg", config["require_semantic_classes"].get(role, 1)),
                  "range_m": row["range_m"], "range_quantity": row["quantity"], "specular_offset_deg": chosen["alpha_deg"]})
pd.DataFrame(glint_rows).to_csv(TABLES / "glint_views.csv", index=False)
sight = scene_lib.line_of_sight(scene_triangles, prims_per_triangle, site_m, written["host_prim"], views, METERS_PER_UNIT, OCCLUSION_TOLERANCE_M)
lighting = scene_lib.lighting_presets(source_stage, registry, preset)
render_presets = [row["preset"] for row in lighting] if RENDER_PRESETS == "all" else RENDER_PRESETS.split(",")
for view in views:
    print(f"[c3fig camera] view={view['name']} range_m={view['range_m']:.4g} focal_mm={view['focal_length_mm']:.4g} bump_fwhm_px={scene_lib.projected_size_px(map_record['bump_fit']['fwhm_scene_m'], view['range_m'], model):.3g} clear={sight[view['name']]['clear']} blocker={sight[view['name']].get('blocker_prim')}", flush=True)
blocked = [name for name, row in sight.items() if not row["clear"]]
if blocked:
    raise RuntimeError(f"camera presets {blocked} see the bump through other geometry: {[sight[name] for name in blocked]}")
display(pd.DataFrame([{k: v for k, v in view.items() if k != "auxiliary_variants"} for view in views]))

# %% [markdown]
# ### 7.1 Roots, Isolation & Truth

# %%
# Compose the roots, diff them and write the truth record.
camera_layer = scene_lib.write_camera_layer(SCENE_ROOT / "cameras.usda", views, tuple(float(v) for v in reference_sidecar["camera_params"]["cameraNearFar"]), METERS_PER_UNIT, UP_AXIS)
root_data = {"scene": scene_name, "target": TARGET, "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "scene_manifest_sha256": scene_pin["manifest_sha256"], "content_label": "C3 flight figure change, test content"}
healthy_root = scene_lib.compose_root(SCENE_ROOT / "healthy_scene.usda", ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "healthy"})
damaged_root = scene_lib.compose_root(SCENE_ROOT / "anomaly_scene.usda", [f"./layers/{written['layer']}", "./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "figure", "anomalies": written["layer"]})
composed = dl.composed_diff(healthy_root, damaged_root, [written["subtree_root"]], {written["host_prim"]: written["host_hole_faces"]})
scene_lib.write_json_atomic(SCENE_ROOT / "isolation.json", {"layer": isolation, "composed": composed})
print(f"[c3fig diff] status={composed['status']} added={composed['added_prims']} attributes={composed['attributes_compared']} changed={composed['changed_outside_declared'][:3]}", flush=True)
if composed["status"] != "PASS":
    raise RuntimeError(f"the figure composition changes the scene outside its subtree and holes: {composed['changed_outside_declared'][:5]}")
GAPS = [{"id": "sign_second_source", "status": "residual", "detail": SIGN_RECORD["residual"], "alternative": f"opd_sign={-OPD_SIGN} inverts every height; slope magnitudes and the observability verdict are unchanged in magnitude"},
        {"id": "strut_shadow_fill", "status": "interpolated", "detail": f"{int(hidden.sum())} unreported hexagon pixels filled by the biharmonic surface; Clough-Tocher comparison differs by up to {fill_rows[1]['fill_diff_max_nm']:.1f} nm WFE; {fill_rows[1]['bump_volume_frac_unreported']:.3f} of the fitted bump volume lies there"},
        {"id": "pupil_clocking", "status": "measured_residual", "detail": f"scene hexagon edges differ from the WSS hexagon by {clocking_deg:+.2f} deg modulo 60; the map follows the sourced V2-V3 axes without rotation"},
        {"id": "pupil_scale", "status": "design_assumption", "detail": f"the map is registered to the segment edges: WSS apothem {wss_apothem_m:.4f} m over scene apothem {host_record['scene_apothem_m']:.4f} m = {EDGE_SCALE:.4f}; heights unscaled, so slopes rise by that factor"},
        {"id": "flight_handedness", "status": "inherited", "detail": mapping["residual_assumption"]},
        {"id": "wss_label_order", "status": "assumption", "detail": "segment C3 is mask label 12 by the HEX<seg>Z keyword order; its pupil position at the flight C3 angle is the check"},
        {"id": "sensing_noise", "status": "carried", "detail": f"the map carries WSS sensing noise ({summary['noise_nm']:.1f} nm WFE rms across other segments) unsmoothed"},
        {"id": "rim_step", "status": "geometry", "detail": f"the patch boundary stands off the host edge by up to {written['ramp']['rim_step_max_m']:.3g} m"},
        {"id": "wss_inputs_location", "status": "not_publishable", "detail": "the WSS products are pinned by MAST URL and sha256 in a scratch attempt, not under /data/shared/raw"}]
truth = {"schema": "c3_segment_figure_truth_v1", "status": "test_content", "anomaly_key": key, "family": "c3_segment_figure", "family_class": "segment_figure", "semantic_class": family["semantic_class"], "footprint_shape": "disc",
         "prim": written["host_prim"], "anomaly_prim": written["patch_prim"], "centroid_world_m": site_m.tolist(), "characteristic_size_m": BUMP_FOOTPRINT_FWHM * map_record["bump_fit"]["fwhm_scene_m"],
         "surface_tangent_world": tangent.tolist(), "surface_bitangent_world": bitangent.tolist(), "segment": SEGMENT, "host": host_record, "map": map_record, "sign": SIGN_RECORD, "quotes": quotes, "sources": [{k: r[k] for k in ("id", "url", "commit", "sha256", "retrieved_at_utc")} for r in source_rows],
         "wss_inputs": wss_inputs, "maps_attempt": MAPS_ATTEMPT.name, "fill": fill_rows, "rigid_body": rigid_rows, "post_repeat_rms_nm": repeat, "layer": {k: v for k, v in written.items() if k not in ("host_hole_faces", "host_holes_after")}, "readback": readback_record, "gaps": GAPS,
         "glint": {"preset": GLINT_PRESET, "sun": suns[GLINT_PRESET], "sun_reaches_bump": sun_sight, "search": {"step_deg": GLINT_STEP_DEG, "max_deg": GLINT_MAX_DEG, "azimuth_step_deg": GLINT_AZ_STEP_DEG}, "rows": glint_rows}}
print(f"[c3fig truth] key={key} footprint_m={truth['characteristic_size_m']:.4f} gaps={[g['id'] for g in GAPS]}", flush=True)

# %% [markdown]
# ## 8. Validation Renders
# Render the healthy and figure roots with RTX path tracing from the same views, exposure, resolution and sample count under the family preset's published Kit contract, one launch per state with the lighting variant switched per view.

# %%
# Run the healthy and figure captures with the device probe beside the figure launch.
sampler.set_phase("render")
CAPTURE_KEYS = ("position", "look_at", "up", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "tag", "require_semantic_classes")
calibration = {"position": reference["position"], "look_at": reference["look_at"], "focal_length_mm": reference["focal_length_mm"], "horizontal_aperture_mm": reference["horizontal_aperture_mm"], "tag": f"published {reference['name']}"}
capture_views = {}
for state in ("healthy", "damaged"):
    rows = [{**calibration, "name": f"{state}__calibration", "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": preset}]}]
    for render_preset in render_presets:
        for view in views:
            rows.append({**{k: v for k, v in view.items() if k in CAPTURE_KEYS}, "name": f"{state}__{render_preset}__{view['name']}", "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": render_preset}]})
    capture_views[state] = rows
scene_lib.write_json_atomic(SCENE_ROOT / "views.json", views)
job_id = os.environ["SLURM_JOB_ID"]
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
    digest = hashlib.sha256("".join(sha256_file(p) for p in (stage_path, camera_layer, *([LAYER_ROOT / written["layer"]] if state == "damaged" else []))).encode() + views_path.read_bytes()).hexdigest()
    stamp, previous = RENDER_ROOT / f"capture_{state}.inputs_sha256", RENDER_ROOT / f"capture_report_{state}.json"
    if stamp.is_file() and stamp.read_text().strip() == digest and previous.is_file() and json.loads(previous.read_text(encoding="utf-8")).get("status") == "MEASURED":
        capture_reports[state] = json.loads(previous.read_text(encoding="utf-8"))
        print(f"[c3fig capture cache hit] state={state} inputs_sha256={digest[:12]} report={previous} age_s={file_age_s(previous):.0f} saved_s={capture_reports[state].get('elapsed_s')}", flush=True)
        continue
    print(f"[c3fig capture cache miss] state={state} inputs_sha256={digest[:12]} views={len(rows)} image={container.DEFAULT_IMAGE} log={RENDER_ROOT / f'capture_{state}.log'}", flush=True)
    probe = None
    if state == "damaged":
        probe_paths[state] = PROBE / f"gpu_probe_{state}.json"
        probe = subprocess.Popen(["jwst-gpu-preflight", "probe", "--seconds", str(PROBE_S), "--uuid", GPU_UUID, "--out", str(probe_paths[state])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    launch_started = time.perf_counter()
    container.run_step(command, log_path=RENDER_ROOT / f"capture_{state}.log", job_id=job_id, workdir=PACKAGE_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                       env={"DT_KIT_CONTRACT": str(contract), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=True)
    if probe is not None:
        output, _ = probe.communicate()
        print(f"[c3fig probe done] returncode={probe.returncode} out={probe_paths[state]} tail={output.strip().splitlines()[-3:] if output else []}", flush=True)
    capture_reports[state] = json.loads(previous.read_text(encoding="utf-8"))
    if capture_reports[state].get("status") != "MEASURED":
        raise RuntimeError(f"capture did not pass: state={state} status={capture_reports[state].get('status')} failure={capture_reports[state].get('failure')}")
    stamp.write_text(digest + "\n", encoding="utf-8")
    print(f"[c3fig capture done] state={state} views={capture_reports[state].get('views')} peak_device_mib={capture_reports[state].get('memory_peak', {}).get('peak_device_used_mib')} elapsed_s={time.perf_counter() - launch_started:.1f}", flush=True)
cost = pd.DataFrame([{"state": state, "view": row["name"], **{k: json.loads((RENDER_ROOT / f"{row['name']}.sidecar.json").read_text(encoding="utf-8"))["timing"][k] for k in ("render_s", "view_total_s")},
                      "launch_elapsed_s": capture_reports[state].get("elapsed_s"), "launch_peak_device_mib": capture_reports[state].get("memory_peak", {}).get("peak_device_used_mib")} for state, rows in capture_views.items() for row in rows])
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
scene_lib.write_json_atomic(PROBE / "render_probe.json", {"job": job_id, "gpu_uuid": GPU_UUID, "budget": budget, "render_s_median": float(cost.render_s.median()), "render_s_max": float(cost.render_s.max()),
                                                          "device_probe": {name: json.loads(path.read_text(encoding="utf-8")) for name, path in probe_paths.items() if path.is_file()}})
print(f"[c3fig cost] views={len(cost)} render_s median={cost.render_s.median():.1f} max={cost.render_s.max():.1f} launches={cost.groupby('state').launch_elapsed_s.first().to_dict()}", flush=True)
display(cost.groupby("state")[["render_s", "view_total_s"]].describe().round(2))

# %% [markdown]
# ## 9. Observability
# Measure every matched pair on the bump footprint with the D-apmc5-346 contrast rule against the same-prim surround, record the largest change over the whole projected segment against the rest of the frame, pass each pair through the inspector camera model at every exposure stop and test the range channel. LWIR is not supported for a segment figure: the LWIR lane models membrane thermal spots, and no segment thermal model exists in the pack.

# %%
# Measure observability per channel.
sampler.set_phase("observability")


def contrast_observable(measured: dict) -> bool:
    """D-apmc5-346: a footprint is observable when its pixels stand out from the same-prim surround of that capture."""
    return bool(measured["contrast_threshold"] is not None and measured["damage_pixels"] and measured["contrast_pixels"] >= measured["resolvable_threshold_px"] and measured["contrast_fraction"] >= measured["contrast_fraction_required"])


target_config = yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/target.yaml").read_text(encoding="utf-8"))


def find_key(node, name):
    """First value stored under a key anywhere in a nested configuration."""
    if isinstance(node, dict):
        if name in node:
            return node[name]
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            found = find_key(item, name)
            if found is not None:
                return found
    return None


specular_classes = {c.strip() for c in str(find_key(target_config, "GLARE_NUMERATOR_CLASSES")["value"]).split(",")}
cam_model, rng_model = sensor_model.camera_model(spec), sensor_model.range_model(spec)
segment_radius_m = host_record["boundary_radius_max_m"]
obs_rows, sensor_rows = [], []
(SCENE_ROOT / "masks").mkdir(parents=True, exist_ok=True)
truth["observability"] = {}
for render_preset, view in tqdm([(p, v) for p in render_presets for v in views], desc="matched pairs"):
    tag = f"{render_preset}__{view['name']}"
    pair = {"id": f"{key}__{tag}", "healthy_view": f"healthy__{tag}", "damaged_view": f"damaged__{tag}"}
    measured = measure_pair(RENDER_ROOT, pair, truth)
    fx_view = view["focal_length_mm"] / 1e3 / model["pixel_pitch_m"]
    segment_px = fx_view * 2 * segment_radius_m / view["range_m"]
    whole = scene_lib.site_change(RENDER_ROOT, pair["healthy_view"], pair["damaged_view"], measured["projected_center_px"], segment_px / 2 + RESOLVABLE_PX, CHANGE_MIN)
    shutil.copy2(RENDER_ROOT / measured["mask"], SCENE_ROOT / "masks" / measured["mask"])
    entry = {**measured, "range_m": view["range_m"], "preset": render_preset, "segment_change": whole, "rgb_observable": contrast_observable(measured), "mask": f"masks/{measured['mask']}"}
    entry["channels"] = {"lwir": {"status": "not_supported", "reason": "no segment thermal model in the pack; the LWIR lane covers membrane spots"}}
    for stops in EXPOSURE_STOPS:
        dst = RENDER_ROOT / "sensor" / f"ev{stops:+g}"
        draws = {state: sensor_model.sensor_view(RENDER_ROOT, dst, f"{state}__{tag}", cam_model, 2.0**stops, sensor_model.draw_seed(SEED, 0, render_preset, view["name"], state, f"ev{stops:+g}")) for state in ("healthy", "damaged")}
        noisy = measure_pair(dst, {**pair, "id": f"{pair['id']}__ev{stops:+g}"}, truth)
        entry["channels"][f"camera_ev{stops:+g}"] = {"observable": contrast_observable(noisy), "contrast_pixels": noisy["contrast_pixels"], "contrast_threshold": noisy["contrast_threshold"], "saturated_fraction": draws["damaged"]["saturated_fraction"], "mean_signal_e": draws["damaged"]["mean_signal_e"]}
        sensor_rows.append({"channel": f"camera_ev{stops:+g}", "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "observable": contrast_observable(noisy), "contrast_pixels": noisy["contrast_pixels"],
                            "contrast_threshold": noisy["contrast_threshold"], "rgb_mae_damage": noisy["rgb_mae_damage"], "saturated_fraction": draws["damaged"]["saturated_fraction"]})
    ranged = sensor_model.range_pair(RENDER_ROOT, pair["healthy_view"], pair["damaged_view"], rng_model, truth["semantic_class"] in specular_classes, RANGE_SAMPLES, sensor_model.draw_seed(SEED, 0, render_preset, view["name"], "range"), RANGE_DETECT_SIGMA)
    entry["channels"]["range"] = ranged
    sensor_rows.append({"channel": "range", "preset": render_preset, "view": view["name"], "range_m": view["range_m"], "observable": ranged["observable"], "true_delta_m": ranged["true_delta_m"], "sigma_m": ranged["sigma_m"]})
    truth["observability"][tag] = entry
    obs_rows.append({"preset": render_preset, "view": view["name"], "range_m": view["range_m"], "status": measured["status"], "rgb_observable": entry["rgb_observable"], "footprint_px": measured["projected_footprint_px"], "damage_pixels": measured["damage_pixels"],
                     "contrast_pixels": measured["contrast_pixels"], "contrast_threshold": measured["contrast_threshold"], "rgb_mae_damage": measured["rgb_mae_damage"], "rgb_mae_band": measured["rgb_mae_band"],
                     "segment_px": segment_px, "segment_max_rgb8": whole["site_max_rgb8"], "segment_pixels_changed": whole["site_pixels_changed"], "outside_p99_rgb8": whole["outside_p99_rgb8"], "outside_max_rgb8": whole["outside_max_rgb8"],
                     "range_true_delta_m": ranged["true_delta_m"], "range_sigma_m": ranged["sigma_m"], "range_observable": ranged["observable"], "camera_observable_any_ev": any(entry["channels"][f"camera_ev{s:+g}"]["observable"] for s in EXPOSURE_STOPS)})
    print(f"[c3fig observability] preset={render_preset} view={view['name']} range_m={view['range_m']:.3g} status={measured['status']} rgb_obs={entry['rgb_observable']} contrast_px={measured['contrast_pixels']} mae={measured['rgb_mae_damage']} band_mae={measured['rgb_mae_band']} segment_max_rgb8={whole['site_max_rgb8']:.0f} segment_changed_px={whole['site_pixels_changed']} outside_max_rgb8={whole['outside_max_rgb8']:.0f} range_delta_m={ranged['true_delta_m']:.3g} sigma_m={ranged['sigma_m']:.3g}", flush=True)
observability = pd.DataFrame(obs_rows)
observability.to_csv(TABLES / "observability.csv", index=False)
pd.DataFrame(sensor_rows).to_csv(TABLES / "observability_channels.csv", index=False)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document([truth], [], registry["truth_access"]["rule"]))
display(observability)

# %% [markdown]
# ### 9.1 Healthy, Figure & Difference
# Show each view's healthy and figure captures cropped around the bump, their per-pixel maximum channel change and the bump footprint mask; the sidecar carries the measured numbers.

# %%
# Draw the matched captures with their masks.
print('[c3_segment_figure_v1] Draw the matched captures with their masks', flush=True)
figure, axes = plt.subplots(len(obs_rows), 4, figsize=(16, 4.0 * len(obs_rows)), squeeze=False)
sidecar_rows = []
for row, (ax_h, ax_d, ax_x, ax_m) in zip(obs_rows, axes, strict=True):
    tag = f"{row['preset']}__{row['view']}"
    entry = truth["observability"][tag]
    images = {state: np.load(RENDER_ROOT / json.loads((RENDER_ROOT / f"{state}__{tag}.sidecar.json").read_text(encoding="utf-8"))["buffers"]["rgb"]["path"])[..., :3] for state in ("healthy", "damaged")}
    u, v = (int(round(c)) for c in entry["projected_center_px"])
    half = max(FIGURE_CROP_PX, int(row["segment_px"] / 2))
    window = (slice(max(v - half, 0), v + half), slice(max(u - half, 0), u + half))
    difference = np.abs(images["damaged"].astype(np.float32) - images["healthy"].astype(np.float32)).max(axis=2)
    for axis, image, title in ((ax_h, images["healthy"][window], "healthy"), (ax_d, images["damaged"][window], "figure")):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(f"{tag} {title}", fontsize=8)
    shown = ax_x.imshow(difference[window], cmap="magma", interpolation="nearest")
    figure.colorbar(shown, ax=ax_x, label="max channel change (RGB8)")
    ax_m.imshow(np.load(SCENE_ROOT / entry["mask"])[window], cmap="gray", interpolation="nearest")
    ax_m.set_title(f"bump footprint {row['footprint_px']:.3g} px, {entry['status']}", fontsize=8)
    for axis in (ax_h, ax_d, ax_x, ax_m):
        axis.axis("off")
    sidecar_rows.append({**{k: row[k] for k in ("preset", "view", "range_m", "status", "rgb_observable", "footprint_px", "segment_max_rgb8", "outside_max_rgb8")}, "crop_window_px": [int(window[1].start), int(window[0].start), 2 * half], "difference_max": float(difference[window].max())})
figure.tight_layout()
figure.savefig(FIGURES / "healthy_figure_difference.png", dpi=100)
scene_lib.write_json_atomic(FIGURES / "healthy_figure_difference.sidecar.json", {"rows": sidecar_rows, "scene": scene_name, "run_id": ATTEMPT_ROOT.name})
plt.show()
print(f"[c3fig figure] saved {FIGURES / 'healthy_figure_difference.png'} rows={len(sidecar_rows)}", flush=True)

# %% [markdown]
# ## 10. Package & Summary
# Write the scene README, REPRODUCE record and manifest, scan for private paths, plot compute by phase and summarise the verdicts with the numbers that carry them.

# %%
# Package the scene folder and summarise the run.
sampler.set_phase("package")
(SCENE_ROOT / "README.md").write_text(f"""# C3 Segment Figure Scene

The measured flight figure change of JWST primary segment {SEGMENT} ({POST} minus {PRE}, WSS OPD), imposed on `{written['host_prim']}` as an isolated displacement layer. Test content; not published.

## Contents

- [1. Layers](#1-layers)
- [2. Truth](#2-truth)

## 1. Layers

- **Figure root:** `anomaly_scene.usda` sublayers `layers/{written['layer']}`, `cameras.usda` and the pinned scene `{scene_pin['deliverable']}@{scene_pin['version']}`.
- **Healthy root:** `healthy_scene.usda` sublayers `cameras.usda` over the same pinned scene.
- **Figure subtree:** `{written['subtree_root']}`; the only opinion outside it is `holeIndices` on the host (see `isolation.json`).

## 2. Truth

- **Field:** `truth/simulator_truth.json` carries the map, its sources with sha256, the sign chain, the gaps and the observability per view under `simulator_truth.damage_labels`.
""", encoding="utf-8")
reproduce = scene_lib.reproduce_record("jwst-inspect/jwst_inspect", commit, entry_point=f"cd jwst_inspect/digital_twin && git checkout {commit} && ROOT=$(python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} | tail -1) && sbatch -p interactive --gres=shard:user:<n> --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE={RUN_MODE},DT_C3FIG_MAPS_ATTEMPT=<maps attempt>,DT_C3FIG_OPD_DIR=<pinned WSS folder> sbatch/run_c3_segment_figure_v1.sbatch",
                                       environment=f"kernel jwst-dt; Isaac Sim container {container.DEFAULT_IMAGE}; Python {sys.version.split()[0]}", inputs=[TARGET_STAGE, Path(camera_pin["file"])], run_record=f"slurm:{job_id}",
                                       extra={"run_mode": RUN_MODE, "attempt_id": ATTEMPT_ROOT.name, "wss_inputs": [{k: r[k] for k in ("file", "url", "sha256")} for r in wss_inputs], "publishable": False,
                                        "not_publishable_because": [*(["test mode"] if RUN_MODE == "test" else []), "WSS products not under /data/shared/raw", "commit not on canonical main", "sign has one code-level source"]})
scene_lib.write_json_atomic(SCENE_ROOT / "REPRODUCE.json", reproduce)
leaks = scene_lib.private_path_scan(SCENE_ROOT)
manifest = scene_lib.write_manifest(SCENE_ROOT)
print(f"[c3fig package] files={manifest['files']} bytes={manifest['total_bytes']} manifest_sha256={manifest['manifest_sha256'][:12]} private_path_files={sorted(leaks)}", flush=True)
if leaks:
    raise RuntimeError(f"the scene folder names private paths in {sorted(leaks)}: {leaks}")
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
for axis, (column, label_text) in zip(axes, (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB")), strict=True):
    axis.plot(compute.minutes, compute[column], color="#76b900")
    axis.set_ylabel(label_text)
    for name, group in compute.groupby("phase", sort=False):
        axis.axvspan(group.minutes.min(), group.minutes.max(), alpha=0.08, color="#3a3a3a")
        if column == "cpu_pct":
            axis.text(group.minutes.min(), axis.get_ylim()[1] * 0.9, name, fontsize=7)
axes[-1].set_xlabel("minutes (device counters are card-wide on a shared card)")
figure.tight_layout()
figure.savefig(FIGURES / "compute_usage.png", dpi=110)
plt.show()
run_summary = {"attempt": ATTEMPT_ROOT.name, "job": job_id, "mode": RUN_MODE, "commit": commit, "map": map_record, "readback": readback_record, "views": len(views), "presets": render_presets,
               "rgb_observable_any": bool(observability.rgb_observable.any()), "camera_observable_any": bool(observability.camera_observable_any_ev.any()), "range_observable_any": bool(observability.range_observable.any()),
               "segment_max_rgb8_max": float(observability.segment_max_rgb8.max()), "elapsed_s": time.perf_counter() - started}
scene_lib.write_json_atomic(OUTPUT_ROOT / "run_summary.json", run_summary)
display(observability[["preset", "view", "range_m", "status", "rgb_observable", "camera_observable_any_ev", "range_observable", "contrast_pixels", "segment_max_rgb8", "outside_max_rgb8", "range_true_delta_m", "range_sigma_m"]])
print(f"[c3fig summary] rgb_observable_any={run_summary['rgb_observable_any']} camera_any={run_summary['camera_observable_any']} range_any={run_summary['range_observable_any']} segment_max_rgb8={run_summary['segment_max_rgb8_max']:.0f} slope_max_urad={map_record['slope_max_urad']:.2f} elapsed_s={run_summary['elapsed_s']:.0f} scene={SCENE_ROOT} summary={OUTPUT_ROOT / 'run_summary.json'}", flush=True)
