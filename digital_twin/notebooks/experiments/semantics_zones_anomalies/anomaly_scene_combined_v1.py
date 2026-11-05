# %% [markdown]
# # 1. Combined JWST Anomaly Scene
# Compose one JWST scene that carries several anomalies at once over the pinned `jwst_inspect_scene`: the C3 mirror crater, one sunshield perforation per recurrence band with its CP3 hot spot, and the recorded sunshield tear, each as the isolated layer its own scene run of record wrote. No physics runs here: the notebook selects the records by rule, copies their layers unchanged, merges the hole lists of hosts several layers cut, proves isolation per layer and composed, renders healthy and combined states with RTX path tracing from every anomaly's own inspector views, and measures each anomaly's observability per capture and channel, the LWIR channel included.
#
# ## Contents
# - [1. Combined JWST Anomaly Scene](#1-combined-jwst-anomaly-scene)
# - [2. Setup & Pins](#2-setup--pins)
# - [3. Inputs Of Record](#3-inputs-of-record)
# - [4. Isolation & Interference](#4-isolation--interference)
# - [5. Scene Composition](#5-scene-composition)
# - [6. Validation Renders](#6-validation-renders)
# - [7. Observability](#7-observability)
# - [8. LWIR Channel](#8-lwir-channel)
# - [9. Figures](#9-figures)
# - [10. Packaging](#10-packaging)
# - [11. Results & Compute](#11-results--compute)
#
# **Goal:** the combined multi-anomaly scene of `digital_twin/jwst_anomaly_scenes` for Group 2 (cards G1-24 and G1-12S, scope D-apmc5-301), built inside the fault pack v2 window (D-apmc5-486) from results already gated or approved.
# **Deliverables:** one scene folder with a healthy root and a combined root, the copied anomaly layers and a realized host-holes layer, cameras, lighting presets, truth with each record's provenance, approval state and gaps, not-drawn truth rows with their reasons, masks, hot-spot profiles, `REPRODUCE.json` and a manifest, plus matched path-traced captures and RGB, camera, range and LWIR observability tables.
# **Acceptance:** every copied layer is byte-identical to its source and passes isolation, no two drawn anomalies define overlapping subtrees, author colliding opinions or replace the same host faces, the composed scene changes nothing outside the drawn subtrees and the declared host faces it removes, every drawn anomaly's prims compose exactly as in its source scene, no other anomaly reaches into an anomaly's measured disc, every truth record validates, and every capture pair is matched.

# %% [markdown]
# ## 2. Setup & Pins
# Load the libraries, read every knob with its default, assert the scheduled GPU and resolve each published input by its pinned `versions/<version>` path.

# %% [markdown]
# ### 2.1 Imports
# Load the libraries this experiment uses, each with its role.

# %%
# Load the libraries this experiment uses, each with its role.
import hashlib  # capture input digests and composed value digests
import importlib.metadata  # installed package versions
import json  # records and capture sidecars
import math  # LWIR window geometry
import os  # documented run parameters
import shutil  # copy masks and hot-spot profiles into the scene folder
import subprocess  # git identity, device query and the background GPU probe
import sys  # interpreter version
import time  # stamps and elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # GPU arrays for the capture measurement
import jsonschema  # truth record validation
import matplotlib.pyplot as plt  # map, capture, LWIR and compute figures
import numpy as np  # host bridging of USD arrays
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
from dtlib import combined_scene as cs  # selection, layer facts, interference, realized holes and combined truth
from dtlib import container  # Kit capture steps inside this allocation
from dtlib import damage_layer as dl  # layer and composed isolation checks
from dtlib import fault_registry  # registry validation
from dtlib import lwir  # LWIR scene render (session A, D-apmc5-376)
from dtlib import lwir_sensor as ls  # LWIR camera chain from the inspector specification v1.1
from dtlib import perforation as pf  # CP3 cell temperatures, band radiance and LWIR ray helpers
from dtlib import sensor_model  # inspector camera noise and range channel
from dtlib import tear_scene as tsc  # instance pixels of named prims inside a disc
from dtlib import telemetry  # background compute sampler
from programs.anomaly_surface import MeshFaces, world_triangles  # host faces and scene triangles for the LWIR scene
from programs.anomaly_visibility import measure_pair  # matched-pair observability

print(f"[combined imports] python={sys.version.split()[0]} numpy={np.__version__} cupy={cp.__version__} warp={wp.__version__} pandas={pd.__version__} jsonschema={importlib.metadata.version('jsonschema')}", flush=True)
print(f"[combined imports] dtlib={Path(dtlib.__file__).parent} combined_scene={cs.__file__} damage_layer={dl.__file__} lwir_sensor={ls.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob comes from the environment with its documented default, and the selection rule, conflict priority and first global id default to the combined-scene configuration. The seed is the project seed; every anomaly's sensor draws seed from the seed plus its combined global id.

# %%
# Resolve the run parameters, assert the GPU and start the compute sampler.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent
STUDY, EXPERIMENT = "semantics_zones_anomalies", "anomaly_scene_combined_v1"
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
TARGET = os.environ.get("DT_TARGET", "jwst")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
SCENE_ATTEMPTS = [Path(p.strip()).resolve() for p in os.environ["DT_COMBINED_SCENE_ATTEMPTS"].split(",") if p.strip()]  # anomaly-scene runs of record whose layers are composed
THERMAL_ATTEMPT = Path(os.environ["DT_COMBINED_THERMAL_ATTEMPT"]).resolve()  # the CP3 sunshield_thermal_v1 run of record (D-apmc5-368)


def attempt_id(path: Path) -> str:
    """The attempt id of an allocated attempt root or of a sealed record's attempt folder."""
    return path.parent.name if path.name == "attempt" else path.name
COMBINED_CONFIG = PACKAGE_ROOT / os.environ.get("DT_COMBINED_CONFIG", f"config/targets/{TARGET}/anomaly_scene_combined_v1.yaml")
combined_cfg = yaml.safe_load(COMBINED_CONFIG.read_text(encoding="utf-8"))
PERCENTILE = float(os.environ.get("DT_COMBINED_PERCENTILE", str(combined_cfg["selection"]["draw_percentile"])))
SCENE_RECORD = os.environ.get("DT_COMBINED_SCENE_RECORD", combined_cfg["selection"]["scene_record"])
DRAWS = os.environ.get("DT_COMBINED_DRAWS", "nearest")  # nearest keeps the draw nearest the percentile per family and band; all keeps every draw
PRIORITY = [v for v in os.environ.get("DT_COMBINED_PRIORITY", ",".join(combined_cfg["selection"]["host_conflict_priority"])).split(",") if v]
FIRST_ID = int(os.environ.get("DT_COMBINED_FIRST_ID", str(combined_cfg["selection"]["first_global_id"])))
FAMILIES = {v for v in os.environ.get("DT_COMBINED_FAMILIES", "").split(",") if v}  # empty draws every family the selection rule keeps
ASSETS_ROOT = Path(os.environ.get("DT_ASSETS_ROOT", "/data/shared/assets"))
CURRENT_CSV = ASSETS_ROOT / "CURRENT.csv"
INSPECTOR_SPEC = PACKAGE_ROOT / os.environ.get("DT_SCENES_INSPECTOR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")  # the visible-channel sheet
LWIR_SPEC = PACKAGE_ROOT / os.environ.get("DT_COMBINED_LWIR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")  # the LWIR camera sheet of the single chain (D-apmc5-376)
THERMAL_CONFIG = PACKAGE_ROOT / os.environ.get("DT_THERMAL_CONFIG", "config/thermal/sunshield_thermal_v1.yaml")
RENDER_PRESETS = os.environ.get("DT_SCENES_RENDER_PRESETS", "family" if RUN_MODE == "test" else "all")  # each anomaly's own family preset, or every lighting preset
EXPOSURE_STOPS = [float(v) for v in os.environ.get("DT_SCENES_EXPOSURE_STOPS", "-1,0,1").split(",")]  # composer v2 design assumption: one stop either side of the sheet exposure
RANGE_SAMPLES = int(os.environ.get("DT_RANGE_SAMPLES", "1"))
RANGE_DETECT_SIGMA = float(os.environ.get("DT_RANGE_DETECT_SIGMA", "3"))  # composer v2 design assumption: observable beyond three standard errors
LWIR_DETECT_SIGMA = float(os.environ.get("DT_LWIR_DETECT_SIGMA", str(RANGE_DETECT_SIGMA)))  # the perforation v2 rule: thermal contrast beyond this many measured NETD
LWIR_RAYS_ACROSS = float(os.environ.get("DT_COMBINED_LWIR_RAYS_ACROSS", "4"))  # supersampling density: rays across the footprint's projected size inside the window block
LWIR_MAX_SAMPLES = int(os.environ.get("DT_COMBINED_LWIR_MAX_SAMPLES_PER_SIDE", "256"))  # supersampling cap per pixel side; a footprint that needs more is recorded as sampling-capped, never as measured
LWIR_SURROUND_PX = int(os.environ.get("G1_12S_CONTRAST_BAND_PX", "24"))  # surround annulus width, the RGB contrast band of programs/anomaly_visibility.py
LWIR_UNSOURCED_MAX = float(os.environ.get("DT_COMBINED_LWIR_UNSOURCED_MAX", str(combined_cfg["lwir"]["unsourced_window_max"])))
LWIR_BOUNDARY_CASE = os.environ.get("DT_COMBINED_LWIR_BOUNDARY_CASE", "high")  # low or high end of the CP3 bracket for the bus and telescope-side bodies, or none to leave them unsourced
LWIR_AGREE_RTOL = float(os.environ.get("DT_COMBINED_LWIR_AGREE_RTOL", "0.05"))  # relative agreement of a perforation's combined LWIR contrast with its source run's
CROSSTALK_BAND_PX = int(os.environ.get("G1_12S_CONTRAST_BAND_PX", "24"))  # the measured disc reaches the footprint plus the contrast surround band
PROBE_S = float(os.environ.get("DT_SCENES_PROBE_S", "120"))
CAPTURE_HEARTBEAT_S = float(os.environ.get("DT_SCENES_CAPTURE_HEARTBEAT_S", "30"))
FIGURE_CROP_PX = int(os.environ.get("DT_SCENES_FIGURE_CROP_PX", "48"))
LWIR_CROP_PX = int(os.environ.get("DT_COMBINED_LWIR_CROP_PX", "32"))
MAP_POINTS = int(os.environ.get("DT_COMBINED_MAP_POINTS", "60000"))  # scene triangle centroids drawn in the anomaly map
POLL_S = float(os.environ.get("DT_SCENES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_SCENES_EXPECTED_GPUS", "1"))
if RUN_MODE not in {"full", "test"}:
    raise ValueError(f"DT_RUN_MODE must be full or test, received {RUN_MODE!r}")
if RENDER_PRESETS not in {"family", "all"}:
    raise ValueError(f"DT_SCENES_RENDER_PRESETS must be family or all, received {RENDER_PRESETS!r}")
if DRAWS not in {"nearest", "all"} or SCENE_RECORD not in {"primary", "all"} or 0.0 not in EXPOSURE_STOPS or not SCENE_ATTEMPTS:
    raise ValueError(f"scene record rule {SCENE_RECORD!r} must be primary or all, exposure stops {EXPOSURE_STOPS} must include 0, and DT_COMBINED_SCENE_ATTEMPTS must name attempts")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("composition checks, captures and measurement require the notebook kernel inside a Slurm GPU allocation")
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"detected {devices} CUDA devices, expected DT_SCENES_EXPECTED_GPUS={EXPECTED_GPUS}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
GPU_UUID = smi.split(",")[0].strip()
budget = subprocess.run(["jwst-gpu-budget"], capture_output=True, text=True).stdout.strip()
print(f"[combined GPU] job={os.environ['SLURM_JOB_ID']} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
print(f"[combined GPU budget] {' | '.join(budget.splitlines())}", flush=True)
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
SCENES, TABLES, FIGURES, PROBE, LWIR_ROOT = (OUTPUT_ROOT / name for name in ("scenes", "tables", "figures", "probe", "lwir"))
for folder in tqdm((SCENES, TABLES, FIGURES, PROBE, LWIR_ROOT), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
wp.init()
sampler = telemetry.Sampler(interval_s=POLL_S, device_uuid=GPU_UUID).start()
sampler.set_phase("pins")
phase_clock = {"pins": time.perf_counter()}
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "notebooks", "config"], cwd=PACKAGE_ROOT, capture_output=True, text=True).stdout.strip()
print(f"[combined params] mode={RUN_MODE} target={TARGET} seed={SEED} percentile={PERCENTILE} scene_record={SCENE_RECORD} draws={DRAWS} priority={PRIORITY} first_id={FIRST_ID} families={sorted(FAMILIES) or 'all'} render_presets={RENDER_PRESETS} attempt={ATTEMPT_ROOT.name} commit={commit} dirty={bool(dirty)}", flush=True)
print(f"[combined params] scene_attempts={[attempt_id(a) for a in SCENE_ATTEMPTS]} thermal={attempt_id(THERMAL_ATTEMPT)} config={COMBINED_CONFIG.relative_to(PACKAGE_ROOT)} exposure_stops={EXPOSURE_STOPS} range_sigma={RANGE_DETECT_SIGMA} lwir_sigma={LWIR_DETECT_SIGMA} lwir_rays_across={LWIR_RAYS_ACROSS} cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ### 2.3 Configuration & Registry
# Load the target configuration and validate its fault registry, which carries the lighting confounders and the truth access rule; read the CP3 layer order the LWIR scene uses.

# %%
# Load the target configuration, the registry and the CP3 layer order.
config = scene_lib.load_target_config(PACKAGE_ROOT, TARGET)
REGISTRY_PATH = PACKAGE_ROOT / config["fault_registry"]
registry = fault_registry.load(REGISTRY_PATH)
problems = fault_registry.validate(registry, PACKAGE_ROOT)["problems"]
for problem in tqdm(problems, desc='anomaly_scene_combined_v1: Load the target configuration, th', leave=False):
    print(f"[combined registry problem] {problem}", flush=True)
if problems:
    raise RuntimeError(f"fault registry {REGISTRY_PATH} has {len(problems)} problems")
truth_schema = json.loads((PACKAGE_ROOT / config["truth_schema"]).read_text(encoding="utf-8"))
thermal_cfg = yaml.safe_load(THERMAL_CONFIG.read_text(encoding="utf-8"))
MEMBRANES, COPIES = thermal_cfg["membranes"]["prims"], thermal_cfg["membranes"]["coated_copies"]
LAYER_OF = {prim: i + 1 for i, prim in enumerate(MEMBRANES)} | {COPIES[0]: 1, COPIES[1]: 2}  # the perforation v2 rule: every mesh beneath a layer root, damage subtrees included, belongs to its layer
FAMILY_CFG = combined_cfg["families"]
print(f"[combined config] target={config['_path']} sha256={config['_sha256'][:12]} registry={REGISTRY_PATH.name} combined={COMBINED_CONFIG.name} sha256={scene_lib.sha256_file(COMBINED_CONFIG)[:12]} families_configured={sorted(FAMILY_CFG)} not_drawn={[r['family_class'] for r in combined_cfg['not_drawn']]}", flush=True)
print(f"[combined layers] membranes={MEMBRANES} copies={COPIES} layer_of={LAYER_OF}", flush=True)

# %% [markdown]
# ### 2.4 Pinned Scene & Camera
# Resolve the scene and the inspector camera at their `versions/<version>` paths with their manifest digests, and read the camera model and the resolvable pixel count.

# %%
# Resolve the pins and the camera model.
scene_pin = scene_lib.resolve_pin(config["scene_pin"], ASSETS_ROOT, CURRENT_CSV)
camera_pin = scene_lib.resolve_pin(config["inspector_camera"], ASSETS_ROOT, CURRENT_CSV)
for pin in tqdm((scene_pin, camera_pin), desc='anomaly_scene_combined_v1: Resolve the pins and the camera m', leave=False):
    print(f"[combined pin] {pin['deliverable']}@{pin['version']} path={pin['versions_path']} manifest_sha256={pin['manifest_sha256'][:12]} current={pin['current_version']} pin_is_current={pin['pin_is_current']}", flush=True)
if not scene_pin["pin_is_current"]:
    raise RuntimeError(f"the pinned scene {scene_pin['version']} is not the published current version {scene_pin['current_version']}")
TARGET_STAGE = Path(scene_pin["file"])
source_stage = Usd.Stage.Open(str(TARGET_STAGE))
METERS_PER_UNIT = float(UsdGeom.GetStageMetersPerUnit(source_stage))
UP_AXIS = str(UsdGeom.GetStageUpAxis(source_stage))
UP = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[UP_AXIS]]
model = scene_lib.camera_model(Path(camera_pin["file"]))
spec = yaml.safe_load(INSPECTOR_SPEC.read_text(encoding="utf-8"))
RESOLVABLE_PX = float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", str(spec["observability"]["resolvable_pixels"]["value"])))
exposure_record = json.loads((Path(scene_pin["versions_path"]) / "lighting_exposure_v1.json").read_text(encoding="utf-8"))
print(f"[combined camera] {model['width']}x{model['height']} pitch_m={model['pixel_pitch_m']} focal_mm={model['focal_length_mm']} fx_px={model['fx_px']:.2f} resolvable_px={RESOLVABLE_PX} meters_per_unit={METERS_PER_UNIT} up={UP_AXIS}", flush=True)

# %% [markdown]
# ## 3. Inputs Of Record
# Read every named anomaly-scene attempt, check its execution report, list every truth record it wrote, and apply the selection rule; then check the CP3 run the perforation hot spots came from and read the leak run's signature table.

# %% [markdown]
# ### 3.1 Source Runs
# One row per source truth record with its attempt, job, mode, commit, scene and the damaged root that carries its layer.

# %%
# List the source runs and their truth records.
sampler.set_phase("inputs")
phase_clock["inputs"] = time.perf_counter()
candidates = []
for attempt in tqdm(SCENE_ATTEMPTS, desc="source attempts"):
    rows = cs.source_candidates(attempt)
    if not rows[0]["provenance"]["execution_passed"]:
        raise RuntimeError(f"source attempt {attempt_id(attempt)} did not pass execution: {rows[0]['provenance']}")
    candidates += rows
    print(f"[combined source] attempt={attempt_id(attempt)} experiment={rows[0]['provenance']['experiment']} job={rows[0]['provenance']['slurm_job']} mode={rows[0]['provenance']['run_mode']} commit={rows[0]['provenance']['commit'][:12]} records={len(rows)} scenes={sorted({r['scene'] for r in rows})}", flush=True)
source_table = pd.DataFrame([{"experiment": c["provenance"]["experiment"], "attempt": c["provenance"]["attempt_id"], "job": c["provenance"]["slurm_job"], "mode": c["provenance"]["run_mode"], "scene": c["scene"],
                              "key": c["record"]["anomaly_key"], "family_class": c["record"]["family_class"], "band": c["band"], "root": c["root"], "layers": ",".join(c["layers"]),
                              "content_label": c["record"].get("content_label")} for c in candidates])
source_table.to_csv(TABLES / "sources.csv", index=False)
display(source_table)

# %% [markdown]
# ### 3.2 Selection Rule
# Records with a seeded severity draw keep, per family class and recurrence band, the draw nearest the configured percentile; every other source scene keeps its primary record per family class unless the rule asks for all. Every record left out names the rule that left it.

# %%
# Apply the selection rule.
chosen, rejected = cs.select(candidates, PERCENTILE, SCENE_RECORD, FAMILIES or None, DRAWS)
label_of = {id(c): f"{c['scene']}:{c['record']['anomaly_key']}" for c in candidates}
selection_rows = [{"source": label_of[id(c)], "family_class": c["record"]["family_class"], "band": c["band"], "selected": True, "rule": "kept"} for c in chosen]
selection_rows += [{"source": f"{c['scene']}:{c['record']['anomaly_key']}", "family_class": c["record"]["family_class"], "band": c["band"], "selected": False, "rule": c["rejected_by"]} for c in rejected]
for row in selection_rows:
    print(f"[combined selection] source={row['source']} family={row['family_class']} band={row['band']} selected={row['selected']} rule='{row['rule']}'", flush=True)
selection_table = pd.DataFrame(selection_rows)
selection_table.to_csv(TABLES / "selection.csv", index=False)
display(selection_table)

# %% [markdown]
# ### 3.3 Thermal Run & Not-Drawn Evidence
# Every selected perforation must carry its hot spot from the named CP3 run; the leak run's signature table supplies the leak row's evidence, and the MLI row cites its decision.

# %%
# Check the CP3 run behind the hot spots and read the not-drawn evidence.
thermal_report = cs.run_report(THERMAL_ATTEMPT)
cp3_tables = THERMAL_ATTEMPT / "outputs/tables"
spot_in = pf.cp3_spot_inputs(cp3_tables)
for c in chosen:
    thermal = c["record"].get("thermal")
    if thermal is not None and thermal["attempt_id"] != attempt_id(THERMAL_ATTEMPT):
        raise RuntimeError(f"{label_of[id(c)]} carries its hot spot from {thermal['attempt_id']}, not the named CP3 run {attempt_id(THERMAL_ATTEMPT)}")
print(f"[combined thermal] attempt={thermal_report['attempt_id']} job={thermal_report['slurm_job']} mode={thermal_report['run_mode']} passed={thermal_report['execution_passed']} si_emittance={spot_in['si_emittance']} vda_emittance={spot_in['vda_emittance']}", flush=True)
not_drawn_evidence = {}
for entry in tqdm(combined_cfg["not_drawn"], desc='anomaly_scene_combined_v1: Check the CP3 run behind the hot ', leave=False):
    evidence = {"decision": entry["decision"]}
    if entry.get("evidence_attempt_knob"):
        attempt = Path(os.environ[entry["evidence_attempt_knob"]]).resolve()
        table = pd.read_csv(attempt / entry["evidence_table"])
        rows = table[table.channel.isin(entry["evidence_channels"])].to_dict(orient="records")
        if len(rows) != len(entry["evidence_channels"]):
            raise RuntimeError(f"{attempt_id(attempt)}/{entry['evidence_table']} lists {len(rows)} of the channels {entry['evidence_channels']}")
        evidence.update(attempt_id=attempt_id(attempt), run=cs.find_key(json.loads((attempt / "outputs/run_summary.json").read_text(encoding="utf-8")), "run_mode"), table=entry["evidence_table"],
                        table_sha256=scene_lib.sha256_file(attempt / entry["evidence_table"]), signatures=rows)
    not_drawn_evidence[entry["family_class"]] = evidence
    print(f"[combined not drawn] family={entry['family_class']} decision={entry['decision']} evidence={ {k: v for k, v in evidence.items() if k != 'signatures'} } signatures={[(r['channel'], r['signature'][:60]) for r in evidence.get('signatures', [])]}", flush=True)

# %% [markdown]
# ## 4. Isolation & Interference
# Prove each selected anomaly's layers isolated on their own, then check every pair of anomalies for overlapping defined subtrees, colliding opinions and host faces both replace, apply the configured conflict priority, and measure how far apart the drawn sites lie.

# %% [markdown]
# ### 4.1 Per-Layer Isolation
# Each layer that names its subtree and host passes the damage-layer isolation check, and every opinion an anomaly's layers author lies inside that anomaly's own defined subtrees or is a hole list on a host it declares.

# %%
# Check each selected anomaly's layers in isolation.
sampler.set_phase("isolation")
phase_clock["isolation"] = time.perf_counter()
facts, isolation_rows = {}, []
for c in tqdm(chosen, desc="layer isolation"):
    label = label_of[id(c)]
    facts[label] = [cs.layer_facts(c["scene_root"] / "layers" / name) for name in c["layers"]]
    owned = [Sdf.Path(p) for f in facts[label] for p in f["owned"]]
    hosts = {f["host_prim"] for f in facts[label] if f["host_prim"]}
    for f in facts[label]:
        stray = [p for p in f["other_outside"] if not any(Sdf.Path(p).GetPrimPath().HasPrefix(o) for o in owned)]
        foreign_holes = sorted(set(f["holes"]) - hosts)
        iso = dl.layer_isolation(c["scene_root"] / "layers" / f["layer"], f["subtree_root"], f["host_prim"]) if f["subtree_root"] and f["host_prim"] else {"status": "not_applicable", "violations": []}
        status = "PASS" if iso["status"] in ("PASS", "not_applicable") and not stray and not foreign_holes else "FAIL"
        isolation_rows.append({"anomaly": label, "layer": f["layer"], "sha256": f["sha256"][:12], "defined": ",".join(f["owned"]), "hole_hosts": ",".join(sorted(f["holes"])), "layer_isolation": iso["status"],
                               "opinions_outside_anomaly": len(stray), "holes_on_undeclared_hosts": len(foreign_holes), "status": status})
        print(f"[combined isolation] anomaly={label} layer={f['layer']} defined={f['owned']} holes={ {h: len(v) for h, v in f['holes'].items()} } layer_isolation={iso['status']} stray={stray[:3]} foreign_holes={foreign_holes} status={status}", flush=True)
isolation_table = pd.DataFrame(isolation_rows)
isolation_table.to_csv(TABLES / "isolation_layers.csv", index=False)
display(isolation_table)
if (isolation_table.status != "PASS").any():
    raise RuntimeError(f"layers fail isolation: {isolation_table[isolation_table.status != 'PASS'][['anomaly', 'layer']].to_dict(orient='records')}")

# %% [markdown]
# ### 4.2 Pairwise Interference
# For every pair of anomalies and every pair of their layers: nested defined subtrees or a shared opinion outside them is a conflict, and two layers holing the same host either merge (disjoint faces) or conflict (shared faces). A layer that holes every face of its host replaces that host.

# %%
# Check every pair of anomalies for interference.
hole_hosts = sorted({h for layers in facts.values() for f in layers for h in f["holes"]})
host_faces = cs.host_face_counts(TARGET_STAGE, hole_hosts)
interference_rows = cs.interference(facts, host_faces)
if not interference_rows:
    raise RuntimeError(f"a combined scene needs at least two anomalies; the selection kept {list(facts)} from {[attempt_id(a) for a in SCENE_ATTEMPTS]}")
interference_table = pd.DataFrame(interference_rows)
interference_table.to_csv(TABLES / "interference.csv", index=False)
for row in tqdm(interference_rows, desc='anomaly_scene_combined_v1: Check every pair of anomalies for', leave=False):
    if row["status"] != "PASS":
        print(f"[combined interference] {row['anomaly_a']}/{row['layer_a']} vs {row['anomaly_b']}/{row['layer_b']} check='{row['check']}' host={row['host']} faces={row.get('faces_a')}/{row.get('faces_b')} of {row.get('host_faces')} shared={row.get('shared_faces')} whole_host={row.get('whole_host_a')}/{row.get('whole_host_b')} status={row['status']}", flush=True)
print(f"[combined interference] pairs={len(interference_rows)} statuses={interference_table.status.value_counts().to_dict()} host_faces={host_faces}", flush=True)
display(interference_table[interference_table.status != "PASS"])

# %% [markdown]
# ### 4.3 Host Conflict Rule
# Where two anomalies replace the same host faces the composition cannot carry both without re-cutting one into the other, which is geometry work outside this composer; the anomaly whose family comes later in the configured priority becomes a not-drawn truth row naming the conflict and the gap.

# %%
# Apply the conflict priority and fix the drawn set and its combined ids.
families_of = {label_of[id(c)]: c["record"]["family_class"] for c in chosen}
drawn_labels, dropped = cs.resolve_conflicts(list(facts), families_of, interference_rows, PRIORITY)
remaining = [r for r in interference_rows if r["status"] == "CONFLICT" and r["anomaly_a"] in drawn_labels and r["anomaly_b"] in drawn_labels]
if remaining:
    raise RuntimeError(f"conflicts remain between drawn anomalies: {remaining[:3]}")
rank = {f: i for i, f in enumerate(PRIORITY)}
drawn_labels = sorted(drawn_labels, key=lambda lab: (rank.get(families_of[lab], len(rank)), lab))
by_label = {label_of[id(c)]: c for c in chosen}
keys = {lab: f"A{FIRST_ID + i:04d}" for i, lab in enumerate(drawn_labels)}
gids = {lab: FIRST_ID + i for i, lab in enumerate(drawn_labels)}
for label, reason in tqdm(dropped.items(), desc='anomaly_scene_combined_v1: Apply the conflict priority and f', leave=False):
    print(f"[combined conflict] not drawn: {label} ({families_of[label]}) because {reason}", flush=True)
for label in drawn_labels:
    print(f"[combined drawn] key={keys[label]} gid={gids[label]} source={label} family={families_of[label]} layers={by_label[label]['layers']}", flush=True)

# %% [markdown]
# ### 4.4 Site Separation
# The distance between every pair of drawn sites, less half of each footprint and, for a perforation, its hot spot's tenth-rise radius, is the clearance a measurement window of one anomaly has before it reaches another.

# %%
# Measure the clearance between drawn sites.
def reach_m(record: dict) -> float:
    """Half the record's footprint, widened to the hot spot's tenth-rise radius when it carries one."""
    spot = (record.get("thermal") or {}).get("spot") or {}
    return max(record["characteristic_size_m"] / 2, spot.get("r_tenth_m", 0.0))


separation_rows = []
for a, b in tqdm([(a, b) for i, a in enumerate(drawn_labels) for b in drawn_labels[i + 1:]], desc='anomaly_scene_combined_v1: Measure the clearance between dra', leave=False):
    ra, rb = by_label[a]["record"], by_label[b]["record"]
    distance = float(np.linalg.norm(np.asarray(ra["centroid_world_m"]) - np.asarray(rb["centroid_world_m"])))
    separation_rows.append({"a": keys[a], "b": keys[b], "distance_m": distance, "reach_a_m": reach_m(ra), "reach_b_m": reach_m(rb), "clearance_m": distance - reach_m(ra) - reach_m(rb)})
separation = pd.DataFrame(separation_rows)
separation.to_csv(TABLES / "site_separation.csv", index=False)
print(f"[combined separation] pairs={len(separation)} min_distance_m={separation.distance_m.min():.4f} min_clearance_m={separation.clearance_m.min():.4f}", flush=True)
display(separation.sort_values("clearance_m"))
if (separation.clearance_m <= 0).any():
    raise RuntimeError(f"drawn sites overlap: {separation[separation.clearance_m <= 0].to_dict(orient='records')}")

# %% [markdown]
# ## 5. Scene Composition
# Copy the drawn anomalies' layers unchanged, write the realized host-holes layer, the cameras of every anomaly's own views and the lighting presets, compose the healthy and combined roots, prove the composed isolation and write the truth.

# %% [markdown]
# ### 5.1 Layers & Host Holes
# Copy each drawn anomaly's layers and the relative assets they name into `layers/` and `materials/`, byte for byte, then write one layer that removes every declared hole face from its host's topology, so the cut films carry no hole list and every launch renders them the same.

# %%
# Copy the layers and write the realized host-holes layer.
sampler.set_phase("compose")
phase_clock["compose"] = time.perf_counter()
SCENE_NAME = combined_cfg["scene_name"]
SCENE_ROOT = SCENES / SCENE_NAME
LAYER_ROOT = SCENE_ROOT / "layers"
LAYER_ROOT.mkdir(parents=True, exist_ok=True)
copied = {lab: cs.copy_scene_files(by_label[lab], SCENE_ROOT) for lab in tqdm(drawn_labels, desc="copy layers")}
copy_failures = cs.verify_copies(copied, SCENE_ROOT, {lab: Path(by_label[lab]["attempt"]) for lab in drawn_labels})
for lab, rows in copied.items():
    for row in rows:
        print(f"[combined copy] key={keys[lab]} source={row['source']} scene_file={row['scene_file']} sha256={row['sha256'][:12]} identical={row['identical_to_source']} source_in_scene={row['source_in_scene']}", flush=True)
drawn_facts = {lab: facts[lab] for lab in drawn_labels}
merged = cs.merged_holes(drawn_facts)
declared_holes = {}
for layers in drawn_facts.values():
    for f in layers:
        for host, faces in f["holes"].items():
            declared_holes.setdefault(host, set()).update(faces)
declared_holes = {h: sorted(v) for h, v in declared_holes.items()}
HOLES_LAYER = "holes_realized.usda"
CONTENT_STATE = "test content" if RUN_MODE == "test" else "full mode"
CONTENT_LABEL = f"combined scene of runs of record, {CONTENT_STATE}; per-anomaly approval and gaps in each truth record; not pack content until CP5b"
# a hole list on a cut film let light through it in some launches and not others; removing the faces makes every launch render the same film
cs.write_realized_holes_layer(LAYER_ROOT / HOLES_LAYER, declared_holes, source_stage, {"scene": SCENE_NAME, "rule": "every declared hole face removed from its host's topology, primvars and face subsets carried onto the kept faces, hole lists cleared", "hosts": ",".join(sorted(declared_holes)), "shared_hosts": ",".join(sorted(merged))})
holes_facts = cs.layer_facts(LAYER_ROOT / HOLES_LAYER)
holes_check = {"layer": HOLES_LAYER, "defined_prims": holes_facts["owned"], "hosts": {h: len(v) for h, v in declared_holes.items()}, "shared_hosts": sorted(merged), "status": "PASS" if not holes_facts["owned"] else "FAIL"}
print(f"[combined holes] layer={HOLES_LAYER} hosts={holes_check['hosts']} shared={holes_check['shared_hosts']} defined={holes_check['defined_prims']} status={holes_check['status']}", flush=True)
if holes_check["status"] != "PASS" or copy_failures:
    raise RuntimeError(f"holes layer {holes_check['status']} or copied files no longer carry their source: {[(f['label'], f['scene_file']) for f in copy_failures]}")

# %% [markdown]
# ### 5.2 Cameras & Lighting
# Every drawn anomaly keeps the views its own scene run rendered, renamed with its combined key; the family preset of each anomaly is the lighting its source views selected, and each family preset's published calibration view, sample count, exposure and Kit contract drive the launches of its anomalies.

# %%
# Build the camera views and the per-preset render settings.
all_views, views_of, family_preset, presets_of = [], {}, {}, {}
lighting_rows = {}
for lab in drawn_labels:
    src, key = by_label[lab], keys[lab]
    family_preset[key] = src["views"][0]["auxiliary_variants"][0]["selection"]
    views_of[key] = [{**v, "name": f"{key}_{v['name']}", "source_view": v["name"], "anomaly_key": key} for v in src["views"]]
    all_views += views_of[key]
    lighting_rows[key] = scene_lib.lighting_presets(source_stage, registry, family_preset[key])
    presets_of[key] = [family_preset[key]] if RENDER_PRESETS == "family" else [row["preset"] for row in lighting_rows[key]]
groups = sorted(set(family_preset.values()))
group_settings = {}
for group in tqdm(groups, desc='anomaly_scene_combined_v1: Build the camera views and the pe', leave=False):
    preset_root = Path(scene_pin["versions_path"]) / "validation_renders" / group
    calibration_name = exposure_record["presets"][group]["calibration_view"]
    reference_views = {v["name"]: v for v in json.loads((preset_root / "views.json").read_text(encoding="utf-8"))}
    sidecar = json.loads((preset_root / f"{calibration_name}.sidecar.json").read_text(encoding="utf-8"))
    group_settings[group] = {"calibration": reference_views[calibration_name], "calibration_name": calibration_name, "spp": int(sidecar["total_spp"]), "exposure": sidecar["exposure"], "contract": preset_root / "kit_contract.json",
                             "near_far": tuple(float(v) for v in sidecar["camera_params"]["cameraNearFar"])}
    print(f"[combined preset] group={group} calibration_view={calibration_name} spp={group_settings[group]['spp']} exposure_s={sidecar['exposure']['exposure_time_s']} contract={group_settings[group]['contract'].name} near_far={group_settings[group]['near_far']} anomalies={[k for k, g in family_preset.items() if g == group]}", flush=True)
for key in keys.values():
    print(f"[combined views] key={key} family_preset={family_preset[key]} render_presets={presets_of[key]} views={[(v['source_view'], v['range_m'], v['range_quantity']) for v in views_of[key]]}", flush=True)
display(pd.DataFrame([{k: v for k, v in view.items() if k != "auxiliary_variants"} for view in all_views]))

# %% [markdown]
# ### 5.3 Root Layers
# Write the camera layer, the healthy root (cameras over the pinned stage) and the combined root (the realized holes layer strongest, then every drawn layer in its source root's order, the cameras and the pinned stage named by its published `versions/<version>` path). Every root only sublayers.

# %%
# Compose the healthy and combined roots.
print('[anomaly_scene_combined_v1] Compose the healthy and combined roots', flush=True)
near = min(s["near_far"][0] for s in group_settings.values())
far = max(s["near_far"][1] for s in group_settings.values())
camera_layer = scene_lib.write_camera_layer(SCENE_ROOT / "cameras.usda", all_views, (near, far), METERS_PER_UNIT, UP_AXIS)
drawn_layers = [name for lab in drawn_labels for name in by_label[lab]["layers"]]
root_data = {"scene": SCENE_NAME, "target": TARGET, "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "scene_manifest_sha256": scene_pin["manifest_sha256"], "content_label": CONTENT_LABEL}
roots = {"healthy": scene_lib.compose_root(SCENE_ROOT / "healthy_scene.usda", ["./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS, {**root_data, "state": "healthy"}),
         "combined": scene_lib.compose_root(SCENE_ROOT / "anomaly_scene.usda", [f"./layers/{HOLES_LAYER}", *[f"./layers/{n}" for n in drawn_layers], "./cameras.usda", str(TARGET_STAGE)], "World", METERS_PER_UNIT, UP_AXIS,
                                            {**root_data, "state": "combined", "anomalies": ",".join(keys[lab] for lab in drawn_labels), "layers": ",".join(drawn_layers)})}
for name, path in tqdm([("cameras", camera_layer), *roots.items()], desc='anomaly_scene_combined_v1: Compose the healthy and combined ', leave=False):
    opened = Sdf.Layer.FindOrOpen(str(path))
    print(f"[combined root] {name}={path.name} sublayers={len(opened.subLayerPaths)} first={list(opened.subLayerPaths)[:2]} sha256={scene_lib.sha256_file(path)[:12]}", flush=True)
realized_check = cs.realized_holes_check(roots["combined"], declared_holes, source_stage)
holes_check["composed"] = realized_check
print(f"[combined holes realized] root={roots['combined'].name} meshes_with_hole_indices={realized_check['meshes_with_hole_indices']} mismatched={realized_check['mismatched']} status={realized_check['status']}", flush=True)
if realized_check["status"] != "PASS":
    raise RuntimeError(f"the combined root still lists holes or a host lost other faces than it declared: {realized_check}")

# %% [markdown]
# ### 5.4 Composed Isolation
# Compare every prim, attribute value and relationship of the healthy and combined compositions: only the drawn subtrees may be new, only the declared host holes may change, and every semantic label must be unchanged. Then compose each drawn anomaly's prims in the combined scene against its own source scene's damaged root, value by value, so no other layer changed them.

# %%
# Diff the healthy and combined compositions and each anomaly against its source composition.
def value_digest(value) -> str:
    """A composed value's digest; an asset path counts by its authored path, since the two compositions resolve it from different folders."""
    if isinstance(value, Sdf.AssetPath):
        return hashlib.sha256(value.path.encode()).hexdigest()
    return dl._value_digest(value)


def subtree_values(stage, root: str) -> dict[str, str]:
    """A digest of every authored attribute value and relationship target under one prim."""
    out = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        for attr in prim.GetAttributes():
            if attr.HasAuthoredValue():
                out[str(attr.GetPath())] = value_digest(attr.Get())
        for rel in prim.GetRelationships():
            out[str(rel.GetPath())] = ",".join(str(t) for t in rel.GetTargets())
    return out


subtrees = [p for lab in drawn_labels for f in drawn_facts[lab] for p in f["owned"]]
t0 = time.perf_counter()
composed = dl.composed_diff(roots["healthy"], roots["combined"], subtrees, declared_holes)
print(f"[combined composed] status={composed['status']} healthy_prims={composed['healthy_prims']} combined_prims={composed['damaged_prims']} added={composed['added_prims']} attributes={composed['attributes_compared']} label_prims={composed['label_prims_compared']} changed={composed['changed_outside_declared'][:3]} declared_holes={ {h: len(v) for h, v in declared_holes.items()} } elapsed_s={time.perf_counter() - t0:.1f}", flush=True)
combined_stage = Usd.Stage.Open(str(roots["combined"]))
match_rows = []
for lab in tqdm(drawn_labels, desc="source compositions"):
    src = by_label[lab]
    source_root_stage = Usd.Stage.Open(str(src["scene_root"] / src["root"]))
    for root in [p for f in drawn_facts[lab] for p in f["owned"]]:
        a, b = subtree_values(source_root_stage, root), subtree_values(combined_stage, root)
        differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        match_rows.append({"key": keys[lab], "subtree": root, "values": len(a), "differ": len(differ), "status": "PASS" if not differ else "FAIL", "first": differ[:2]})
    for f in drawn_facts[lab]:
        for host, faces in f["holes"].items():
            # the realized layer removed exactly the declared union of each host's hole faces, which holds this anomaly's faces
            removed = set(declared_holes.get(host, []))
            kept = set(faces) <= removed and host not in realized_check["mismatched"] and host not in realized_check["meshes_with_hole_indices"]
            match_rows.append({"key": keys[lab], "subtree": f"{host}.faces_removed", "values": len(faces), "differ": len(set(faces) - removed), "status": "PASS" if kept else "FAIL", "first": []})
match_table = pd.DataFrame(match_rows)
match_table.to_csv(TABLES / "source_composition_match.csv", index=False)
scene_lib.write_json_atomic(SCENE_ROOT / "isolation.json", {"layers": isolation_rows, "holes_layer": holes_check, "composed": composed, "source_composition_match": match_rows, "interference": interference_rows, "conflicts_dropped": dropped})
display(match_table)
if composed["status"] != "PASS" or (match_table.status != "PASS").any():
    raise RuntimeError(f"composition interferes: composed={composed['status']} source match failures={match_table[match_table.status != 'PASS'].to_dict(orient='records')[:3]}")

# %% [markdown]
# ### 5.5 Truth Records
# Each drawn anomaly keeps its source truth record, re-keyed for this scene, with its source run's provenance, the copied layer digests, its approval state and every named gap, and observability joins after the captures. The C3 figure and any other conflict-dropped record, MLI and the leak plume become not-drawn rows with their reasons.

# %%
# Build and validate the truth records and the not-drawn rows.
truths = {}
for lab in tqdm(drawn_labels, desc='anomaly_scene_combined_v1: Build and validate the truth reco', leave=False):
    src = by_label[lab]
    family = src["record"]["family_class"]
    extra = [{"decision": None, "gap": f"source run is {src['provenance']['run_mode']} mode"}] if src["provenance"]["run_mode"] != "full" else []
    record = cs.combined_record(src, gids[lab], keys[lab], SEED, scene_pin, CONTENT_LABEL, FAMILY_CFG.get(family, {}), copied[lab], extra)
    if "layer1_meshes" in record:
        record.update(tsc.layer1_prims(record["layer1_meshes"]))
    if "thermal" in record:
        record["combined"]["thermal_approval"] = FAMILY_CFG["thermal_anomaly"]["approval"]
        record["combined"]["gaps"] += FAMILY_CFG["thermal_anomaly"]["gaps"]
    record["combined"]["views"] = [v["name"] for v in views_of[keys[lab]]]
    jsonschema.validate(record, truth_schema)
    truths[keys[lab]] = record
    print(f"[combined truth] key={keys[lab]} gid={gids[lab]} family={family} source={record['combined']['source']['attempt_id']}:{record['combined']['source']['anomaly_key']} approval={record['combined']['approval']['state']} ({record['combined']['approval']['decision']}) gaps={len(record['combined']['gaps'])} schema=PASS", flush=True)
next_id = FIRST_ID + len(drawn_labels)
not_drawn = []
for lab, reason in dropped.items():
    src = by_label[lab]
    family = src["record"]["family_class"]
    gap = {"decision": None, "gap": f"carrying {family} with the anomaly it conflicts with needs one re-cut into the other's patch, geometry this composer does not do"}
    not_drawn.append(cs.not_drawn_record(src, next_id, TARGET, family, f"host conflict: {reason}", None, None, {**FAMILY_CFG.get(family, {}), "gaps": FAMILY_CFG.get(family, {}).get("gaps", []) + [gap]}))
    next_id += 1
for entry in combined_cfg["not_drawn"]:
    not_drawn.append(cs.not_drawn_record(None, next_id, TARGET, entry["family_class"], entry["reason"], entry["decision"], not_drawn_evidence[entry["family_class"]], FAMILY_CFG.get(entry["family_class"])))
    next_id += 1
for row in not_drawn:
    print(f"[combined not drawn] gid={row['global_anomaly_id']} family={row['family_class']} decision={row.get('decision')} reason='{row['reason'][:140]}'", flush=True)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document(list(truths.values()), not_drawn, registry["truth_access"]["rule"]))
print(f"[combined truth] wrote {SCENE_ROOT / 'truth/simulator_truth.json'} drawn={len(truths)} not_drawn={len(not_drawn)}", flush=True)

# %% [markdown]
# ## 6. Validation Renders
# Render the healthy and combined roots with RTX path tracing from every drawn anomaly's views; the anomalies of one family preset share a launch with that preset's published calibration view, sample count, exposure and Kit contract, so each matched pair is rendered as its source scene rendered it.

# %% [markdown]
# ### 6.1 Capture Views
# Name each capture by state, lighting preset and view so every launch writes into one folder without collisions; the lighting variant switches per view.

# %%
# Build the matched capture views of both states for each family-preset launch.
print('[anomaly_scene_combined_v1] Build the matched capture views of both states for each family-preset launch', flush=True)
sampler.set_phase("render")
phase_clock["render"] = time.perf_counter()
CAPTURE_KEYS = ("position", "look_at", "up", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "tag", "require_semantic_classes")
STATES = ("healthy", "combined")
capture_views = {}
for state in tqdm(STATES, desc='anomaly_scene_combined_v1: Build the matched capture views o', leave=False):
    for group in groups:
        cal = group_settings[group]["calibration"]
        rows = [{**{k: v for k, v in cal.items() if k in CAPTURE_KEYS}, "tag": f"published {group_settings[group]['calibration_name']}", "name": f"{state}__{group}__calibration",
                 "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": group}]}]
        for key in [k for k, g in family_preset.items() if g == group]:
            for preset in presets_of[key]:
                for view in views_of[key]:
                    row = {k: v for k, v in view.items() if k in CAPTURE_KEYS}
                    row.update(name=f"{state}__{preset}__{view['name']}", auxiliary_variants=[{"prim": "/World/Environment", "set": "lighting", "selection": preset}])
                    rows.append(row)
        capture_views[(state, group)] = rows
print(f"[combined views] launches={len(capture_views)} views_per_launch={ {f'{s}/{g}': len(r) for (s, g), r in capture_views.items()} } resolution={model['width']}x{model['height']}", flush=True)
scene_lib.write_json_atomic(SCENE_ROOT / "views.json", all_views)
scene_lib.write_json_atomic(SCENE_ROOT / "lighting_presets.json", {"owner": "/World/Environment", "variant_set": "lighting", "family_presets": family_preset, "presets": lighting_rows, "rendered": presets_of})

# %% [markdown]
# ### 6.2 Capture Launches
# Launch the pinned Isaac Sim container as a step of this allocation once per state and family preset; the first combined launch runs beside the device probe. A launch whose report passed on identical root, layer and view digests is reused, with a cache line naming its age.

# %%
# Run the healthy and combined captures with the device probe beside the first combined launch.
job_id, visible = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not job_id or not visible:
    raise RuntimeError("labelled renders require an active Slurm GPU allocation")
RENDER_ROOT = OUTPUT_ROOT / "renders"
RENDER_ROOT.mkdir(parents=True, exist_ok=True)
capture_reports, probe_paths = {}, {}
for (state, group), rows in tqdm(list(capture_views.items()), desc="capture launches"):
    tag = f"{state}_{group}"
    views_path = RENDER_ROOT / f"views_{tag}.json"
    scene_lib.write_json_atomic(views_path, rows)
    settings, exposure = group_settings[group], group_settings[group]["exposure"]
    command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(roots[state]), "--out-dir", str(RENDER_ROOT), "--views", str(views_path), "--width", str(model["width"]), "--height", str(model["height"]),
               "--total-spp", str(settings["spp"]), "--report", str(RENDER_ROOT / f"capture_report_{tag}.json"), "--contract", str(settings["contract"]), "--exposure-mode", "fixed", "--exposure-calibration-view", f"{state}__{group}__calibration",
               "--png", "container", "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]), "--f-number", str(exposure["f_number"]),
               "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma",
               "--annotators", "rgb,HdrColor,distance_to_camera,normals,semantic_segmentation,instance_segmentation,instance_id_segmentation", "--semantic-types", "class",
               "--variant-settle-updates", os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8")]
    inputs = [roots[state], camera_layer, *([LAYER_ROOT / HOLES_LAYER, *[LAYER_ROOT / n for n in drawn_layers]] if state == "combined" else [])]
    stage_digest = hashlib.sha256("".join(scene_lib.sha256_file(p) for p in inputs).encode() + views_path.read_bytes()).hexdigest()
    stamp, report_path = RENDER_ROOT / f"capture_{tag}.inputs_sha256", RENDER_ROOT / f"capture_report_{tag}.json"
    if stamp.is_file() and stamp.read_text().strip() == stage_digest and report_path.is_file() and json.loads(report_path.read_text(encoding="utf-8")).get("status") == "MEASURED":
        capture_reports[(state, group)] = json.loads(report_path.read_text(encoding="utf-8"))
        print(f"[combined capture cache hit] launch={tag} inputs_sha256={stage_digest[:12]} report={report_path} age_s={file_age_s(report_path):.0f} saved_s={capture_reports[(state, group)].get('elapsed_s')}", flush=True)
        continue
    print(f"[combined capture cache miss] launch={tag} inputs_sha256={stage_digest[:12]} previous_report={report_path.is_file()}", flush=True)
    probe = None
    if state == "combined" and not probe_paths:
        probe_paths[tag] = PROBE / f"gpu_probe_{tag}.json"
        probe = subprocess.Popen(["jwst-gpu-preflight", "probe", "--seconds", str(PROBE_S), "--uuid", GPU_UUID, "--out", str(probe_paths[tag])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f"[combined probe start] pid={probe.pid} seconds={PROBE_S} uuid={GPU_UUID} out={probe_paths[tag]}", flush=True)
    launch_started = time.perf_counter()
    print(f"[combined capture start] launch={tag} stage={roots[state].name} views={len(rows)} spp={settings['spp']} image={container.DEFAULT_IMAGE} log={RENDER_ROOT / f'capture_{tag}.log'}", flush=True)
    container.run_step(command, log_path=RENDER_ROOT / f"capture_{tag}.log", job_id=job_id, workdir=PACKAGE_ROOT, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                       env={"DT_KIT_CONTRACT": str(settings["contract"]), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=True)
    if probe is not None:
        output, _ = probe.communicate()
        print(f"[combined probe done] returncode={probe.returncode} tail={output.strip().splitlines()[-3:] if output else []}", flush=True)
    capture_reports[(state, group)] = json.loads(report_path.read_text(encoding="utf-8"))
    if capture_reports[(state, group)].get("status") != "MEASURED":
        raise RuntimeError(f"capture did not pass: launch={tag} status={capture_reports[(state, group)].get('status')} failure={capture_reports[(state, group)].get('failure')}")
    stamp.write_text(stage_digest + "\n", encoding="utf-8")
    print(f"[combined capture done] launch={tag} views={capture_reports[(state, group)].get('views')} peak_device_mib={capture_reports[(state, group)].get('memory_peak', {}).get('peak_device_used_mib')} elapsed_s={time.perf_counter() - launch_started:.1f}", flush=True)

# %% [markdown]
# ### 6.3 Capture Cost
# Tabulate the render time of every view and the peak device memory of every launch from the capture reports and sidecars, with the device probe's summary.

# %%
# Tabulate GPU time and memory per view and launch.
cost_rows = []
for (state, group), rows in tqdm(capture_views.items(), desc='anomaly_scene_combined_v1: Tabulate GPU time and memory per ', leave=False):
    report_row = capture_reports[(state, group)]
    for row in rows:
        sidecar = json.loads((RENDER_ROOT / f"{row['name']}.sidecar.json").read_text(encoding="utf-8"))
        cost_rows.append({"launch": f"{state}_{group}", "state": state, "group": group, "preset": row["auxiliary_variants"][0]["selection"], "view": row["name"], "render_s": sidecar["timing"]["render_s"], "view_total_s": sidecar["timing"]["view_total_s"],
                          "spp": sidecar.get("total_spp"), "launch_elapsed_s": report_row.get("elapsed_s"), "launch_peak_device_mib": report_row.get("memory_peak", {}).get("peak_device_used_mib"), "launch_peak_process_mib": report_row.get("memory_peak", {}).get("peak_process_mib")})
cost = pd.DataFrame(cost_rows)
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
probes = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in probe_paths.items() if path.is_file()}
render_probe = {"job": job_id, "gpu_uuid": GPU_UUID, "counters_scope": "nvidia-smi and NVML report the whole shared card, so SM and memory include co-tenant jobs; per-view render time and the capture's own memory probe are this job's cost",
                "gres": os.environ.get("SLURM_JOB_GRES") or os.environ.get("SLURM_GRES"), "budget": budget, "views": int(len(cost)), "render_s_total": float(cost.render_s.sum()), "render_s_median": float(cost.render_s.median()),
                "render_s_max": float(cost.render_s.max()), "launch_elapsed_s": cost.groupby("launch").launch_elapsed_s.first().to_dict(), "launch_peak_device_mib": cost.groupby("launch").launch_peak_device_mib.first().to_dict(),
                "budget_mib": float(subprocess.run(["jwst-gpu-budget", "--mib"], capture_output=True, text=True).stdout.strip() or "nan"), "device_probe": probes}
scene_lib.write_json_atomic(PROBE / "render_probe.json", render_probe)
print(f"[combined cost] views={render_probe['views']} render_s total={render_probe['render_s_total']:.1f} median={render_probe['render_s_median']:.1f} max={render_probe['render_s_max']:.1f} launches={render_probe['launch_elapsed_s']} peak_device_mib={render_probe['launch_peak_device_mib']} budget_mib={render_probe['budget_mib']}", flush=True)
display(cost.groupby(["launch", "preset"]).agg(views=("view", "count"), render_s=("render_s", "sum"), launch_s=("launch_elapsed_s", "first")).reset_index())

# %% [markdown]
# ## 7. Observability
# Measure each drawn anomaly on the footprints its source scene measured, in every capture pair of its views, and check that no other anomaly reaches into its measured disc.

# %% [markdown]
# ### 7.1 Matched Pairs & Cross-Talk
# For each anomaly, preset, view and footprint, measure the pair with the source run's rule (D-apmc5-346: observable when the footprint stands out from the same-prim surround), record the site's largest change, count the pixels of every other drawn anomaly's prims inside the footprint plus the contrast band, and copy every mask into the scene folder.

# %%
# Measure every matched pair and the cross-talk.
sampler.set_phase("observability")
phase_clock["observability"] = time.perf_counter()
CHANGE_MIN = float(os.environ.get("G1_12S_RGB_CHANGE_MIN", str(1 / 255)))


def contrast_observable(measured: dict) -> bool:
    """D-apmc5-346: a footprint is observable in a capture when its pixels stand out from the same-prim surround of that capture, whatever its projected size."""
    return bool(measured["contrast_threshold"] is not None and measured["damage_pixels"] and measured["contrast_pixels"] >= measured["resolvable_threshold_px"]
                and measured["contrast_fraction"] >= measured["contrast_fraction_required"])


source_obs = {keys[lab]: by_label[lab]["record"].get("observability", {}) for lab in drawn_labels}
foreign = {keys[lab]: [p for other in drawn_labels if other != lab for f in drawn_facts[other] for p in f["owned"]] for lab in drawn_labels}
obs_rows, primary_fp = [], {}
(SCENE_ROOT / "masks").mkdir(parents=True, exist_ok=True)
pairs = [(k, p, v) for k in truths for p in presets_of[k] for v in views_of[k]]
for key, preset, view in tqdm(pairs, desc="matched pairs"):
    truth = truths[key]
    tag = f"{preset}__{view['name']}"
    src_entry = source_obs[key].get(f"{preset}/{view['source_view']}")
    fps = cs.footprints(truth, src_entry)
    primary_fp[key] = next(iter(fps))
    record = {"range_m": view["range_m"], "range_quantity": view["range_quantity"], "preset": preset, "source_view": view["source_view"], "footprints": {}, "channels": {"render_rgb": {}}}
    pair = {"healthy_view": f"healthy__{tag}", "damaged_view": f"combined__{tag}"}
    for name, override in fps.items():
        measured = measure_pair(RENDER_ROOT, {**pair, "id": f"{key}__{name}__{tag}"}, {**truth, **override})
        shutil.copy2(RENDER_ROOT / measured["mask"], SCENE_ROOT / "masks" / measured["mask"])
        radius = measured["projected_footprint_px"] / 2 + CROSSTALK_BAND_PX
        talk = {state: tsc.behind_pixels(RENDER_ROOT, f"{state}__{tag}", foreign[key], measured["projected_center_px"], radius) for state in STATES}
        record["footprints"][name] = {**measured, "mask": f"masks/{measured['mask']}", "crosstalk": {"radius_px": radius, "other_anomaly_pixels": talk["combined"]["behind_pixels"], "healthy_pixels": talk["healthy"]["behind_pixels"]}}
        record["channels"]["render_rgb"][f"{name}_observable"] = contrast_observable(measured)
        obs_rows.append({"key": key, "family": truth["family_class"], "channel": "render_rgb", "footprint": name, "preset": preset, "view": view["source_view"], "range_m": view["range_m"], "status": measured["status"],
                         "observable": contrast_observable(measured), "source_observable": cs.source_verdict(src_entry, name), "footprint_px": measured["projected_footprint_px"], "damage_pixels": measured["damage_pixels"],
                         "contrast_pixels": measured["contrast_pixels"], "rgb_mae_damage": measured["rgb_mae_damage"], "crosstalk_pixels": talk["combined"]["behind_pixels"], "crosstalk_disc_pixels": talk["combined"]["disc_pixels"]})
        print(f"[combined observability] key={key} preset={preset} view={view['source_view']} footprint={name} range_m={view['range_m']:.4g} status={measured['status']} footprint_px={measured['projected_footprint_px']:.3g} damage_px={measured['damage_pixels']} contrast_px={measured['contrast_pixels']} observable={obs_rows[-1]['observable']} source={obs_rows[-1]['source_observable']} crosstalk_px={talk['combined']['behind_pixels']}", flush=True)
    main = record["footprints"][primary_fp[key]]
    record["site_change"] = scene_lib.site_change(RENDER_ROOT, pair["healthy_view"], pair["damaged_view"], main["projected_center_px"], main["projected_footprint_px"] / 2 + RESOLVABLE_PX, CHANGE_MIN)
    truth.setdefault("observability", {})[f"{preset}/{view['name']}"] = record
observability = pd.DataFrame(obs_rows)
observability.to_csv(TABLES / "observability.csv", index=False)
display(observability)
if (observability.crosstalk_pixels > 0).any():
    raise RuntimeError(f"another anomaly reaches into a measured disc: {observability[observability.crosstalk_pixels > 0][['key', 'preset', 'view', 'footprint', 'crosstalk_pixels']].to_dict(orient='records')}")

# %% [markdown]
# ### 7.2 Camera & Range Channels
# Pass every matched capture through the inspector camera model of the visible-channel sheet at the sheet exposure and the exposure-change stops, each frame with its own draw seeded from the project seed and the anomaly's combined id, and measure every footprint again; the range channel reads the boresight return of each pair against the sheet's error.

# %%
# Measure observability through the camera model at every exposure stop and through the range channel.
sampler.set_phase("sensor")
phase_clock["sensor"] = time.perf_counter()
cam_model, rng_model = sensor_model.camera_model(spec), sensor_model.range_model(spec)
target_config = yaml.safe_load((PACKAGE_ROOT / f"config/targets/{TARGET}/target.yaml").read_text(encoding="utf-8"))
specular_classes = {c.strip() for c in str(cs.find_key(target_config, "GLARE_NUMERATOR_CLASSES")["value"]).split(",")}
SENSOR_ROOT = RENDER_ROOT / "sensor"
sensor_rows = []
for (key, preset, view), stops in tqdm([(p, s) for p in pairs for s in EXPOSURE_STOPS], desc="camera model"):
    truth, gid = truths[key], truths[key]["global_anomaly_id"]
    tag = f"{preset}__{view['name']}"
    dst = SENSOR_ROOT / f"ev{stops:+g}"
    draws = {state: sensor_model.sensor_view(RENDER_ROOT, dst, f"{state}__{tag}", cam_model, 2.0 ** stops, sensor_model.draw_seed(SEED, gid, preset, view["name"], state, f"ev{stops:+g}")) for state in STATES}
    channel = {"exposure_s": cam_model["exposure_s"] * 2.0 ** stops, "exposure_stops": stops, "draws": draws}
    for name, override in cs.footprints(truth, source_obs[key].get(f"{preset}/{view['source_view']}")).items():
        loss = measure_pair(dst, {"id": f"{key}__{name}__{tag}__ev{stops:+g}", "healthy_view": f"healthy__{tag}", "damaged_view": f"combined__{tag}"}, {**truth, **override})
        channel[f"{name}_observable"] = contrast_observable(loss)
        channel[name] = {k: loss[k] for k in ("status", "damage_pixels", "contrast_pixels", "contrast_threshold", "rgb_mae_damage")}
        sensor_rows.append({"key": key, "family": truth["family_class"], "channel": f"camera_ev{stops:+g}", "footprint": name, "preset": preset, "view": view["source_view"], "range_m": view["range_m"], "status": loss["status"],
                            "observable": contrast_observable(loss), "source_observable": cs.source_verdict(source_obs[key].get(f"{preset}/{view['source_view']}"), name, f"camera_ev{stops:+g}"),
                            "contrast_pixels": loss["contrast_pixels"], "mean_signal_e": draws["combined"]["mean_signal_e"], "saturated_fraction": draws["combined"]["saturated_fraction"]})
        print(f"[combined camera model] key={key} preset={preset} view={view['source_view']} ev={stops:+g} footprint={name} status={loss['status']} observable={sensor_rows[-1]['observable']} source={sensor_rows[-1]['source_observable']} contrast_px={loss['contrast_pixels']} mean_e={draws['combined']['mean_signal_e']:.0f} sat={draws['combined']['saturated_fraction']:.4f}", flush=True)
    truth["observability"][f"{preset}/{view['name']}"]["channels"][f"camera_ev{stops:+g}"] = channel
for key, preset, view in tqdm(pairs, desc="range channel"):
    truth = truths[key]
    tag = f"{preset}__{view['name']}"
    ranged = sensor_model.range_pair(RENDER_ROOT, f"healthy__{tag}", f"combined__{tag}", rng_model, truth["semantic_class"] in specular_classes, RANGE_SAMPLES,
                                     sensor_model.draw_seed(SEED, truth["global_anomaly_id"], preset, view["name"], "range"), RANGE_DETECT_SIGMA)
    truth["observability"][f"{preset}/{view['name']}"]["channels"]["range"] = ranged
    sensor_rows.append({"key": key, "family": truth["family_class"], "channel": "range", "footprint": "boresight", "preset": preset, "view": view["source_view"], "range_m": view["range_m"], "status": "measured" if ranged["valid_pairs"] else "dropout",
                        "observable": ranged["observable"], "source_observable": (source_obs[key].get(f"{preset}/{view['source_view']}") or {}).get("channels", {}).get("range", {}).get("observable"),
                        "true_delta_m": ranged["true_delta_m"], "sigma_m": ranged["sigma_m"]})
    print(f"[combined range] key={key} preset={preset} view={view['source_view']} boresight_m={ranged['healthy_range_m']:.4f} true_delta_m={ranged['true_delta_m']:.3g} sigma_m={ranged['sigma_m']:.3g} observable={ranged['observable']}", flush=True)
channel_table = pd.concat([observability, pd.DataFrame(sensor_rows)], ignore_index=True)
channel_table.to_csv(TABLES / "observability_channels.csv", index=False)
scene_lib.write_json_atomic(TABLES / "sensor_models.json", {"camera": cam_model, "range": rng_model, "specular_classes": sorted(specular_classes), "spec": str(INSPECTOR_SPEC.relative_to(PACKAGE_ROOT))})
display(channel_table.pivot_table(index=["key", "footprint", "preset", "view"], columns="channel", values="observable", aggfunc="first"))

# %% [markdown]
# ### 7.3 Source Agreement
# Where the source run measured the same footprint, preset, view and channel, its verdict is compared with the combined scene's; a disagreement would mean the composition changed what an anomaly shows.

# %%
# Compare each combined verdict with its source run's verdict.
agree = channel_table[channel_table.source_observable.notna()].copy()
agree["agrees"] = agree.observable.astype(bool) == agree.source_observable.astype(bool)
agreement = agree.groupby(["key", "channel"]).agg(compared=("agrees", "size"), agree=("agrees", "sum")).reset_index()
agreement.to_csv(TABLES / "source_agreement.csv", index=False)
print(f"[combined agreement] compared={int(agreement.compared.sum())} agree={int(agreement['agree'].sum())} disagreements={agree[~agree.agrees][['key', 'channel', 'footprint', 'preset', 'view']].to_dict(orient='records')[:6]}", flush=True)
display(agreement)

# %% [markdown]
# ## 8. LWIR Channel
# Build the LWIR scene of the healthy and combined compositions: every sunshield face takes its CP3 patch temperature, each drawn perforation adds its CP3 hot spot around its deposit point on layer 2, and every other body is an unsourced temperature (the perforation v2 rule). Render band radiance with `lwir.render` and pass it through `lwir_sensor.camera_frame` (the single LWIR chain, D-apmc5-376) from each anomaly's inspector views.

# %% [markdown]
# ### 8.1 LWIR Faces & Hot Spots
# Classify every triangle by layer and coating side with the emittances the CP3 run recorded; each damage micro-triangle takes the temperature of the replaced host triangle beneath it, and the hot spots are each perforation's source profile, read from its run of record.

# %%
# Build the LWIR face tables of both states with the hot spots.
sampler.set_phase("lwir")
phase_clock["lwir"] = time.perf_counter()
lwir_cfg = ls.LwirConfig.from_spec(LWIR_SPEC)
lwir_settings = ls.knobs()
render_knobs = lwir.lwir_knobs(RUN_MODE)
if LWIR_BOUNDARY_CASE not in ("low", "high", "none"):
    raise ValueError(f"DT_COMBINED_LWIR_BOUNDARY_CASE must be low, high or none, not {LWIR_BOUNDARY_CASE!r}")
# The bus and telescope-side bodies take one end of the CP3 bracket (the temperatures and emittances its run of record solved both ends of), so a crater on the mirror reads measured instead of unsourced.
bracket = pd.read_csv(cp3_tables / "bracket.csv")
pick = (lambda column: float(bracket[column].min())) if LWIR_BOUNDARY_CASE == "low" else (lambda column: float(bracket[column].max()))
BOUNDARY = {} if LWIR_BOUNDARY_CASE == "none" else {
    b["name"]: {"prims": b["prims"], "slot": 3 + i, "temperature_k": pick({"spacecraft_bus": "bus_k", "telescope_side": "cold_k"}[b["name"]]), "emittance": pick({"spacecraft_bus": "bus_eps", "telescope_side": "cold_eps"}[b["name"]])}
    for i, b in enumerate(yaml.safe_load(THERMAL_CONFIG.read_text(encoding="utf-8"))["boundaries"])}
EPS_SUN = [spot_in["si_emittance"], spot_in["vda_emittance"], 1.0, *[b["emittance"] for b in BOUNDARY.values()]]  # slots: Si-faced layers 1-2, VDA layers 3-5, unsourced bodies, then the boundaries
EPS_SPACE = [spot_in["vda_emittance"], spot_in["vda_emittance"], 1.0, *[b["emittance"] for b in BOUNDARY.values()]]
scene_lib.write_json_atomic(TABLES / "lwir_boundary_case.json", {"case": LWIR_BOUNDARY_CASE, "bracket": str(cp3_tables / "bracket.csv"), "bracket_sha256": scene_lib.sha256_file(cp3_tables / "bracket.csv"), "boundaries": BOUNDARY})
print(f"[combined lwir boundaries] case={LWIR_BOUNDARY_CASE} { {k: (v['temperature_k'], v['emittance']) for k, v in BOUNDARY.items()} } bracket_rows={len(bracket)}", flush=True)
patch_m = json.loads((THERMAL_ATTEMPT / "outputs/figures/layer_maps.sidecar.json").read_text(encoding="utf-8"))["patch_m"]
cells = pf.CellTemperatures(str(TARGET_STAGE), MEMBRANES, pd.read_parquet(cp3_tables / "reference_temperatures.parquet"), patch_m)
STACK_NORMAL = np.asarray(cells.frame[3])
print(f"[combined CP3 frame] patch_m={patch_m} patches={cells.check['patches']} table={cells.check['table_patches']} area_max_rel_error={cells.check['area_max_rel_error']:.2e}", flush=True)
if cells.check["patches"] != cells.check["table_patches"]:
    raise RuntimeError(f"the CP3 patch numbering does not reproduce: {cells.check}")
hot_spots = []
for lab in tqdm(drawn_labels, desc='anomaly_scene_combined_v1: Build the LWIR face tables of bot', leave=False):
    record, key = truths[keys[lab]], keys[lab]
    if "thermal" not in record:
        continue
    profile = pd.read_csv(by_label[lab]["attempt"] / record["thermal"]["profile"])
    deposit = record["footprints"]["deposit"]
    host_root = next(root for root in LAYER_OF if deposit["prim"].startswith(root + "/"))
    centre = np.asarray(deposit["centroid_world_m"]) / METERS_PER_UNIT
    hot_spots.append({"key": key, "layer": LAYER_OF[host_root], "uv": cells.uv(centre[None])[0], "rc_m": profile.r_m.to_numpy(), "rise_k": profile.rise_k.to_numpy(), "spot": record["thermal"]["spot"], "centre_world_m": deposit["centroid_world_m"],
                      "profile": record["thermal"]["profile"], "profile_sha256": scene_lib.sha256_file(by_label[lab]["attempt"] / record["thermal"]["profile"]), "source": by_label[lab]["scene"]})
    print(f"[combined hot spot] key={key} layer={LAYER_OF[host_root]} peak_k={record['thermal']['spot']['peak_rise_k']:.3f} r_half_mm={record['thermal']['spot']['r_half_m'] * 1e3:.2f} r_tenth_mm={record['thermal']['spot']['r_tenth_m'] * 1e3:.2f} cells={len(profile)} source={by_label[lab]['scene']}", flush=True)


def layer_value(prim_path: str) -> int:
    """The CP3 layer a prim belongs to, 0 for every body outside the sunshield layer roots."""
    return next((v for root_path, v in LAYER_OF.items() if prim_path.startswith(root_path + "/")), 0)


replaced_hosts = {}
for lab in drawn_labels:
    for f in drawn_facts[lab]:
        if f["subtree_root"] and f["host_prim"] and f["holes"].get(f["host_prim"]) and layer_value(f["host_prim"]):
            host = replaced_hosts.setdefault(f["host_prim"], {"faces": MeshFaces(source_stage.GetPrimAtPath(f["host_prim"])), "leaves": []})
            host["leaves"].append({"key": keys[lab], "layer": f["layer"], "subtree_root": f["subtree_root"], "hole_faces": f["holes"][f["host_prim"]]})
print(f"[combined lwir hosts] { {h: [(leaf['key'], leaf['layer'], len(leaf['hole_faces'])) for leaf in v['leaves']] for h, v in replaced_hosts.items()} }", flush=True)
replaced_rows = []


def lwir_faces(root: Path, spots: list[dict], leaves: bool) -> dict:
    """Triangles, slots, sun sides and band radiance of one composed state; damage micro-triangles take their replaced host triangle's CP3 temperature, and the hot spots add to their layers."""
    stage = Usd.Stage.Open(str(root))
    xcache, tris, owners = UsdGeom.XformCache(), [], []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
            block = world_triangles(prim, xcache)
            tris.append(block)
            owners.extend([str(prim.GetPath())] * len(block))
    tris, owner_text = np.concatenate(tris), np.asarray(owners, dtype=object).astype(str)
    layer = np.zeros(len(tris), dtype=np.int64)
    for root_path, value in LAYER_OF.items():
        layer[np.char.startswith(owner_text, root_path + "/")] = value
    centroid = tris.mean(axis=1)
    temp, known = np.full(len(tris), np.nan), np.zeros(len(tris), dtype=np.int32)
    for value in range(1, len(MEMBRANES) + 1):
        m = layer == value
        t, found = cells.lookup(value, centroid[m])
        temp[m], known[m] = t, found.astype(np.int32)
    # CP3 holds one temperature per scene triangle, so each micro-triangle takes the temperature of the replaced host triangle beneath it (the perforation v2 rule)
    for host_prim, host in (replaced_hosts.items() if leaves else []):
        for leaf in host["leaves"]:
            m = np.char.startswith(owner_text, leaf["subtree_root"] + "/")
            host_tri = host["faces"].tri_world[np.isin(host["faces"].tri_face, leaf["hole_faces"])]
            c0 = host_tri.reshape(-1, 3).mean(axis=0)
            _, _, axes_pca = np.linalg.svd(host_tri.reshape(-1, 3) - c0, full_matrices=False)
            plane = axes_pca[:2].T
            idx = pf.containing_triangle((centroid[m] - c0) @ plane, (host_tri - c0) @ plane)
            if np.any(idx < 0):
                raise RuntimeError(f"{int((idx < 0).sum())} micro-triangles of {leaf['layer']} lie over no replaced host triangle of {host_prim}")
            t, found = cells.lookup(layer_value(host_prim), host_tri.mean(axis=1)[idx])
            temp[m], known[m] = t, found.astype(np.int32)
            replaced_rows.append({"root": Path(root).name, "key": leaf["key"], "layer": leaf["layer"], "host": host_prim, "micro_triangles": int(m.sum()), "replaced_host_triangles": int(len(host_tri)), "known": int(found.sum())})
            print(f"[combined lwir leaf] key={leaf['key']} layer={leaf['layer']} host={host_prim} micro_triangles={int(m.sum())} replaced_host_triangles={len(host_tri)} known={int(found.sum())}", flush=True)
    rise = np.zeros(len(tris))
    for spot in spots:
        m = layer == spot["layer"]
        r = np.linalg.norm(cells.uv(centroid[m]) - spot["uv"], axis=1) * METERS_PER_UNIT
        rise[m] += np.interp(r, spot["rc_m"], spot["rise_k"], right=0.0)
    temp = temp + rise
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    slot = np.where(layer == 0, 2, np.where(layer <= 2, 0, 1)).astype(np.int32)
    for boundary in BOUNDARY.values():
        m = (layer == 0) & np.logical_or.reduce([np.char.startswith(owner_text, prim + "/") | (owner_text == prim) for prim in boundary["prims"]])
        temp[m], known[m], slot[m] = boundary["temperature_k"], 1, boundary["slot"]
    radiance = np.where(known == 1, pf.planck_band(np.nan_to_num(temp, nan=1.0), lwir_cfg, lwir_settings["band_nodes"]), 0.0)
    return {"tris": tris * METERS_PER_UNIT, "normal": normal, "slot": slot, "sunward": (normal @ -STACK_NORMAL > 0).astype(np.int32), "known": known, "radiance": radiance, "temperature": temp, "rise": rise, "layer": layer, "owner": owner_text}


def warp_mesh(f: dict) -> tuple:
    """The device mesh and per-triangle arrays lwir.render traces."""
    return (wp.Mesh(points=wp.array(f["tris"].reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device="cuda:0"), indices=wp.array(np.arange(len(f["tris"]) * 3, dtype=np.int32), dtype=wp.int32, device="cuda:0")),
            wp.array(f["normal"].astype(np.float32), dtype=wp.vec3, device="cuda:0"), wp.array(f["sunward"], dtype=wp.int32, device="cuda:0"), wp.array(f["slot"], dtype=wp.int32, device="cuda:0"))


lwir_state = {}
for state, spots in (("healthy", []), ("combined", hot_spots)):
    t0 = time.perf_counter()
    faces_l = lwir_faces(roots[state], spots, state == "combined")
    lwir_state[state] = (faces_l, warp_mesh(faces_l))
    print(f"[combined lwir faces] state={state} triangles={len(faces_l['tris'])} known={int(faces_l['known'].sum())} rise_max_k={faces_l['rise'].max():.4f} seconds={time.perf_counter() - t0:.1f}", flush=True)
pd.DataFrame(replaced_rows).to_csv(TABLES / "lwir_replaced_hosts.csv", index=False)
print(f"[combined lwir camera] {ls.LwirSensor(lwir_cfg, settings=lwir_settings).describe()}", flush=True)
display(pd.DataFrame(replaced_rows))

# %% [markdown]
# ### 8.2 Frames & Thermal Contrast
# From each anomaly's inspector views, render both states with the LWIR camera's lens and array at one ray per pixel and supersample a block around the site with several rays across the footprint's projected size, then pass the radiance through `camera_frame` noise-free for the contrast and with noise for the surround NETD. The footprint is observable when the largest noise-free change inside the window exceeds the detection multiple of the measured NETD; a window whose mean unsourced fraction exceeds the configured share reads as unsourced, and a footprint that needs more rays per pixel side than the cap reads as sampling-capped rather than measured.

# %%
# Render the LWIR frames and measure the thermal contrast per anomaly and range.
lwir_rows, lwir_frames = [], {}
spot_of = {s["key"]: s for s in hot_spots}
for key in tqdm(list(truths), desc="lwir anomalies"):
    truth = truths[key]
    site_m = np.asarray(truth["centroid_world_m"])
    size = truth["characteristic_size_m"]
    reach = max(spot_of[key]["spot"]["r_tenth_m"], size / 2) if key in spot_of else size / 2
    for view in [v for v in views_of[key] if v["range_quantity"] != "diagnostic_not_inspector"]:
        position, look_at = np.asarray(view["position"]) * METERS_PER_UNIT, np.asarray(view["look_at"]) * METERS_PER_UNIT
        origins, dirs = lwir.camera_rays(position, look_at - position, UP, lwir_cfg.focal_length_m, lwir_cfg.pixel_pitch_m, lwir_cfg.width, lwir_cfg.height)
        col, row = pf.project(position, look_at, UP, site_m, lwir_cfg.focal_length_m, lwir_cfg.pixel_pitch_m, lwir_cfg.width, lwir_cfg.height)
        pixel_m = view["range_m"] * lwir_cfg.pixel_pitch_m / lwir_cfg.focal_length_m
        radius_px = reach / pixel_m + lwir_settings["psf_radius_px"] + math.ceil(lwir_cfg.defocus_blur_px(view["range_m"]) / 2) + 1
        samples_required = max(1, math.ceil(LWIR_RAYS_ACROSS * pixel_m / size))
        samples = min(samples_required, LWIR_MAX_SAMPLES)
        rows_i = np.arange(max(0, math.floor(row - radius_px)), min(lwir_cfg.height - 1, math.ceil(row + radius_px)) + 1)
        cols_i = np.arange(max(0, math.floor(col - radius_px)), min(lwir_cfg.width - 1, math.ceil(col + radius_px)) + 1)
        sub_o, sub_d = pf.subpixel_rays(position, look_at, UP, lwir_cfg.focal_length_m, lwir_cfg.pixel_pitch_m, lwir_cfg.width, lwir_cfg.height, rows_i, cols_i, samples)
        frames = {}
        for state in STATES:
            f, mesh = lwir_state[state]
            t0 = time.perf_counter()
            native = lwir.render(*mesh, EPS_SUN, EPS_SPACE, f["radiance"], f["known"], origins, dirs, render_knobs)
            block = lwir.render(*mesh, EPS_SUN, EPS_SPACE, f["radiance"], f["known"], sub_o, sub_d, render_knobs)
            radiance = native[0].reshape(lwir_cfg.height, lwir_cfg.width).copy()
            unknown = native[2].reshape(lwir_cfg.height, lwir_cfg.width).copy()
            radiance[np.ix_(rows_i, cols_i)] = block[0].reshape(len(rows_i), len(cols_i), -1).mean(axis=2)
            unknown[np.ix_(rows_i, cols_i)] = block[2].reshape(len(rows_i), len(cols_i), -1).mean(axis=2)
            rendered = (radiance.ravel(), native[1], unknown.ravel())
            frames[state] = {"clean": ls.camera_frame(ls.LwirSensor(lwir_cfg, settings=lwir_settings), rendered, view["range_m"], noise=False),
                             "noisy": ls.camera_frame(ls.LwirSensor(lwir_cfg, settings=lwir_settings), rendered, view["range_m"], noise=True),
                             "first_face": native[1].reshape(lwir_cfg.height, lwir_cfg.width), "seconds": time.perf_counter() - t0}
        yy, xx = np.ogrid[:lwir_cfg.height, :lwir_cfg.width]
        r2 = (xx - col) ** 2 + (yy - row) ** 2
        window, annulus = r2 <= radius_px**2, (r2 > radius_px**2) & (r2 <= (radius_px + LWIR_SURROUND_PX) ** 2)
        delta = frames["combined"]["clean"]["apparent_k"] - frames["healthy"]["clean"]["apparent_k"]
        peak = int(np.argmax(np.where(window, np.abs(delta), -1.0)))
        contrast = float(np.abs(delta).ravel()[peak])
        first = frames["combined"]["first_face"]
        f_comb = lwir_state["combined"][0]
        sourced = (first >= 0) & (f_comb["known"][np.clip(first, 0, None)] == 1)
        noise_pixels = sourced & annulus
        noise_k = float((frames["combined"]["noisy"]["apparent_k"] - frames["combined"]["clean"]["apparent_k"])[noise_pixels].std()) if noise_pixels.any() else float("nan")
        threshold = LWIR_DETECT_SIGMA * noise_k
        unknown_window = frames["combined"]["clean"]["unknown_fraction"][window]
        unsourced = float(unknown_window.mean())
        status = "unsourced" if unsourced > LWIR_UNSOURCED_MAX else ("sampling_capped" if samples < samples_required else "measured")
        row_out = {"key": key, "family": truth["family_class"], "channel": "lwir", "footprint": "hole_and_spot" if key in spot_of else primary_fp[key], "preset": "lighting_independent", "view": view["source_view"], "range_m": view["range_m"],
                   "pixel_footprint_m": pixel_m, "footprint_px": size / pixel_m, "window_radius_px": radius_px, "projected_px": [col, row], "in_frame": bool(0 <= col < lwir_cfg.width and 0 <= row < lwir_cfg.height),
                   "samples_per_side": samples, "samples_required": samples_required, "sampling_capped": samples < samples_required, "contrast_k": contrast, "signed_contrast_k": float(delta.ravel()[peak]), "threshold_k": threshold, "measured_noise_k": noise_k, "noise_pixels": int(noise_pixels.sum()),
                   "netd_lens_k": lwir_cfg.netd_lens_k, "window_unknown_mean": unsourced, "window_unknown_max": float(unknown_window.max()), "status": status, "observable": bool(status == "measured" and np.isfinite(threshold) and contrast >= threshold),
                   "window_first_face_layers": sorted({int(v) for v in f_comb["layer"][first[window][first[window] >= 0]]})}
        lwir_rows.append(row_out)
        lwir_frames[(key, view["source_view"])] = frames
        np.savez_compressed(LWIR_ROOT / f"lwir_{key}_{view['source_view']}.npz", **{f"{s}_{k}": frames[s][k]["apparent_k"] for s in frames for k in ("clean", "noisy")})
        for preset in presets_of[key]:
            truth["observability"][f"{preset}/{view['name']}"]["channels"]["lwir"] = {**row_out, "decision": "D-apmc5-376", "spec": str(LWIR_SPEC.relative_to(PACKAGE_ROOT)), "lighting_independent": True}
        print(f"[combined lwir] key={key} view={view['source_view']} range_m={view['range_m']:.4g} footprint_px={row_out['footprint_px']:.3g} samples={samples} required={samples_required} contrast_k={contrast:.5f} threshold_k={threshold:.4f} noise_k={noise_k:.4f} unknown_mean={unsourced:.3f} unknown_max={row_out['window_unknown_max']:.3f} status={status} observable={row_out['observable']} seconds={frames['combined']['seconds']:.1f}", flush=True)
lwir_table = pd.DataFrame(lwir_rows)
lwir_table.to_csv(TABLES / "observability_lwir.csv", index=False)
channel_table = pd.concat([channel_table, lwir_table], ignore_index=True)
channel_table.to_csv(TABLES / "observability_channels.csv", index=False)
display(lwir_table[["key", "family", "view", "range_m", "footprint_px", "contrast_k", "threshold_k", "measured_noise_k", "window_unknown_mean", "window_unknown_max", "status", "observable"]])

# %% [markdown]
# ### 8.3 LWIR Source Agreement
# Each drawn perforation's combined thermal contrast is set against the contrast its source run measured in the same view, with the same face temperatures, hot spot and sampling rule; a difference beyond the tolerance would mean another layer or hot spot of the combined scene reached its window.

# %%
# Compare each perforation's combined LWIR contrast with its source run's.
lwir_agree_rows = []
for lab in tqdm(drawn_labels, desc="anomaly_scene_combined_v1: Compare each perforation's combin", leave=False):
    key = keys[lab]
    if key not in spot_of:
        continue
    src_table = pd.read_csv(by_label[lab]["attempt"] / "outputs/tables/observability_lwir.csv")
    for row_out in [r for r in lwir_rows if r["key"] == key]:
        src = src_table[(src_table.scene == by_label[lab]["scene"]) & (src_table.view == row_out["view"])]
        if src.empty:
            continue
        s = src.iloc[0]
        rel = abs(row_out["contrast_k"] / float(s.contrast_k) - 1) if float(s.contrast_k) else float("nan")
        lwir_agree_rows.append({"key": key, "view": row_out["view"], "combined_contrast_k": row_out["contrast_k"], "source_contrast_k": float(s.contrast_k), "relative_difference": rel, "tolerance": LWIR_AGREE_RTOL,
                                "agrees": bool(rel <= LWIR_AGREE_RTOL), "combined_observable": row_out["observable"], "source_observable": bool(s.observable)})
        print(f"[combined lwir agreement] key={key} view={row_out['view']} combined_k={row_out['contrast_k']:.5f} source_k={float(s.contrast_k):.5f} rel={rel:.4f} tol={LWIR_AGREE_RTOL} observable={row_out['observable']}/{bool(s.observable)}", flush=True)
lwir_agreement = pd.DataFrame(lwir_agree_rows)
lwir_agreement.to_csv(TABLES / "lwir_source_agreement.csv", index=False)
display(lwir_agreement)
for truth in truths.values():
    jsonschema.validate(truth, truth_schema)
scene_lib.write_json_atomic(SCENE_ROOT / "truth/simulator_truth.json", scene_lib.truth_document(list(truths.values()), not_drawn, registry["truth_access"]["rule"]))
print(f"[combined truth] observability joined and revalidated: {SCENE_ROOT / 'truth/simulator_truth.json'}", flush=True)

# %% [markdown]
# ## 9. Figures
# Show where the anomalies sit on the observatory, each anomaly's healthy and combined captures with their difference, and its LWIR frames; every figure ships a sidecar with the numbers it shows.

# %% [markdown]
# ### 9.1 Anomaly Map
# Plot a sample of the scene's triangle centroids in two projections with every drawn site and every not-drawn site that has one.

# %%
# Draw the anomaly map.
print('[anomaly_scene_combined_v1] Draw the anomaly map', flush=True)
sampler.set_phase("figures")
phase_clock["figures"] = time.perf_counter()
centroids = lwir_state["healthy"][0]["tris"].mean(axis=1)
pick = np.random.default_rng(SEED).choice(len(centroids), size=min(MAP_POINTS, len(centroids)), replace=False)
figure, axes = plt.subplots(1, 2, figsize=(15, 7))
map_rows = [{"key": k, "family": t["family_class"], "drawn": True, "centroid_world_m": t["centroid_world_m"]} for k, t in truths.items()]
map_rows += [{"key": f"gid {r['global_anomaly_id']}", "family": r["family_class"], "drawn": False, "centroid_world_m": r["source"]["centroid_world_m"]} for r in not_drawn if r.get("source")]
for axis, (i, j) in zip(axes, ((0, 1), (0, 2)), strict=True):
    axis.scatter(centroids[pick, i], centroids[pick, j], s=0.2, c="#3a3a3a", alpha=0.4)
    for m in map_rows:
        c = np.asarray(m["centroid_world_m"])
        axis.scatter(c[i], c[j], s=60, marker="o" if m["drawn"] else "x", color="#76b900" if m["drawn"] else "#d04040")
        axis.annotate(f"{m['key']} {m['family']}", (c[i], c[j]), fontsize=7)
    axis.set_xlabel("xyz"[i] + " (m)")
    axis.set_ylabel("xyz"[j] + " (m)")
    axis.set_aspect("equal")
axes[0].set_title("drawn (o) and not-drawn (x) anomaly sites, top view")
axes[1].set_title("side view")
figure.tight_layout()
figure.savefig(FIGURES / "anomaly_map.png", dpi=110)
scene_lib.write_json_atomic(FIGURES / "anomaly_map.sidecar.json", {"sites": map_rows, "points_drawn": int(len(pick)), "scene": SCENE_NAME, "run_id": ATTEMPT_ROOT.name})
print(f"[combined figure] wrote {FIGURES / 'anomaly_map.png'} sites={len(map_rows)} points={len(pick)}", flush=True)
plt.show()

# %% [markdown]
# ### 9.2 Healthy, Combined & Difference
# For each anomaly's family preset and inspector view, show the healthy and combined captures cropped around the projected site with the healthy-to-combined difference.

# %%
# Draw the matched captures and their differences.
print('[anomaly_scene_combined_v1] Draw the matched captures and their differences', flush=True)
rows_shown = [(k, v) for k in truths for v in views_of[k]]
figure, axes = plt.subplots(len(rows_shown), 3, figsize=(13, 4.0 * len(rows_shown)), squeeze=False)
sidecar_rows = []
for (key, view), (ax_h, ax_d, ax_x) in zip(rows_shown, axes, strict=True):
    tag = f"{family_preset[key]}__{view['name']}"
    entry = truths[key]["observability"][f"{family_preset[key]}/{view['name']}"]
    main = entry["footprints"][primary_fp[key]]
    images = {}
    for state in tqdm(STATES, desc='anomaly_scene_combined_v1: Draw the matched captures and the', leave=False):
        sidecar = json.loads((RENDER_ROOT / f"{state}__{tag}.sidecar.json").read_text(encoding="utf-8"))
        images[state] = np.load(RENDER_ROOT / sidecar["buffers"]["rgb"]["path"])[..., :3]
    u, v = (int(round(c)) for c in main["projected_center_px"])
    half = max(FIGURE_CROP_PX, int(main["projected_footprint_px"]))
    window = (slice(max(v - half, 0), v + half), slice(max(u - half, 0), u + half))
    difference = np.abs(images["combined"].astype(np.float32) - images["healthy"].astype(np.float32)).max(axis=2)
    for axis, image, title in ((ax_h, images["healthy"][window], "healthy"), (ax_d, images["combined"][window], "combined")):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(f"{key} {truths[key]['family_class']} {view['source_view']} {view['range_m']:.3g} m {title}", fontsize=8)
    shown = ax_x.imshow(difference[window], cmap="magma", interpolation="nearest")
    figure.colorbar(shown, ax=ax_x, label="max channel change (RGB8)")
    ax_x.set_title(f"difference; {main['status']}, {primary_fp[key]} {main['projected_footprint_px']:.3g} px", fontsize=8)
    for axis in (ax_h, ax_d, ax_x):
        axis.axis("off")
    sidecar_rows.append({"key": key, "preset": family_preset[key], "view": view["source_view"], "range_m": view["range_m"], "footprint": primary_fp[key], "status": main["status"], "footprint_px": main["projected_footprint_px"],
                         "difference_max": float(difference[window].max()), "site_max_rgb8": entry["site_change"]["site_max_rgb8"], "crop_window_px": [int(window[1].start), int(window[0].start), 2 * half]})
figure.tight_layout()
figure.savefig(FIGURES / "healthy_combined_difference.png", dpi=90)
scene_lib.write_json_atomic(FIGURES / "healthy_combined_difference.sidecar.json", {"rows": sidecar_rows, "scene": SCENE_NAME, "content_label": CONTENT_LABEL, "run_id": ATTEMPT_ROOT.name})
print(f"[combined figure] wrote {FIGURES / 'healthy_combined_difference.png'} rows={len(sidecar_rows)}", flush=True)
plt.show()

# %% [markdown]
# ### 9.3 LWIR Frames
# Show each anomaly's healthy noise-free frame, combined noisy frame and noise-free difference around its site at each inspector range.

# %%
# Draw the LWIR frames.
print('[anomaly_scene_combined_v1] Draw the LWIR frames', flush=True)
figure, axes = plt.subplots(len(lwir_rows), 3, figsize=(15, 4.2 * len(lwir_rows)), squeeze=False)
lwir_sidecar = []
for (ax_h, ax_n, ax_d), row_out in zip(axes, lwir_rows, strict=True):
    frames = lwir_frames[(row_out["key"], row_out["view"])]
    col, rw = (int(round(v)) for v in row_out["projected_px"])
    half = max(LWIR_CROP_PX, int(row_out["window_radius_px"]) * 2)
    win = (slice(max(rw - half, 0), rw + half), slice(max(col - half, 0), col + half))
    for axis, image, title in ((ax_h, frames["healthy"]["clean"]["apparent_k"], "healthy noise-free"), (ax_n, frames["combined"]["noisy"]["apparent_k"], "combined with noise")):
        shown = axis.imshow(image[win], cmap="inferno", interpolation="nearest")
        figure.colorbar(shown, ax=axis, label="apparent K")
        axis.set_title(f"{row_out['key']} {row_out['family']} {row_out['view']} {row_out['range_m']:.3g} m {title}", fontsize=8)
    delta = frames["combined"]["clean"]["apparent_k"] - frames["healthy"]["clean"]["apparent_k"]
    shown = ax_d.imshow(delta[win], cmap="coolwarm", interpolation="nearest")
    figure.colorbar(shown, ax=ax_d, label="combined minus healthy K")
    ax_d.set_title(f"{row_out['status']}: contrast {row_out['contrast_k']:.4f} K vs threshold {row_out['threshold_k']:.3f} K", fontsize=8)
    lwir_sidecar.append({k: row_out[k] for k in ("key", "family", "view", "range_m", "contrast_k", "threshold_k", "measured_noise_k", "window_unknown_mean", "window_unknown_max", "status", "observable")} | {"crop": [int(win[1].start), int(win[0].start), 2 * half]})
figure.tight_layout()
figure.savefig(FIGURES / "lwir_frames.png", dpi=80)
scene_lib.write_json_atomic(FIGURES / "lwir_frames.sidecar.json", {"rows": lwir_sidecar, "camera": {"lens": lwir_cfg.lens, "netd_lens_k": lwir_cfg.netd_lens_k}, "run_id": ATTEMPT_ROOT.name})
print(f"[combined figure] wrote {FIGURES / 'lwir_frames.png'} rows={len(lwir_sidecar)}", flush=True)
plt.show()

# %% [markdown]
# ## 10. Packaging
# Copy the hot-spot profiles into the scene's `thermal/` folder, write the Group 2 README, `REPRODUCE.json` and the manifest, then scan the scene folder for private paths. The record says why the scene is not publishable.

# %%
# Write the thermal sidecar, README, REPRODUCE.json and manifest and scan for private paths.
sampler.set_phase("package")
phase_clock["package"] = time.perf_counter()
THERMAL_DIR = SCENE_ROOT / "thermal"
THERMAL_DIR.mkdir(parents=True, exist_ok=True)
for spot in tqdm(hot_spots, desc='anomaly_scene_combined_v1: Write the thermal sidecar, README', leave=False):
    # data only: a sealed record's read-only mode would stop a resumed run from rewriting the sidecar
    shutil.copyfile(by_label[next(lab for lab in drawn_labels if keys[lab] == spot["key"])]["attempt"] / spot["profile"], THERMAL_DIR / f"hot_spot_{spot['key']}.csv")
scene_lib.write_json_atomic(THERMAL_DIR / "hot_spots.json", {"decision": "D-apmc5-368", "cp3_attempt": attempt_id(THERMAL_ATTEMPT), "approval": FAMILY_CFG["thermal_anomaly"]["approval"], "gaps": FAMILY_CFG["thermal_anomaly"]["gaps"],
                                                             "rule": "each perforation's CP3 hot spot rises the layer-2 faces around its deposit point by the radial profile; the LWIR chain reads it, no USD layer carries it",
                                                             "spots": [{"key": s["key"], "profile": f"hot_spot_{s['key']}.csv", "profile_sha256": s["profile_sha256"], "centre_world_m": s["centre_world_m"], "layer": s["layer"],
                                                                        **{k: v for k, v in s["spot"].items() if k in ("peak_rise_k", "r_half_m", "r_tenth_m", "hole_d_m", "gap_m", "alpha", "film", "background_k")}} for s in hot_spots]})
readme = (
    f"""# {TARGET.upper()} Combined Anomaly Scene: {SCENE_NAME}

"""
    f"""## Contents

- [1. Layout](#1-layout)
- [2. Anomalies](#2-anomalies)
- [3. Truth Access](#3-truth-access)
- [4. Status](#4-status)

"""
    f"""## 1. Layout

- **Combined root:** `anomaly_scene.usda` sublayers `layers/{HOLES_LAYER}`, every drawn anomaly's layers in `layers/`, `cameras.usda` and the pinned `{scene_pin['deliverable']}/versions/{scene_pin['version']}` stage.
- **Anomaly layers:** byte-identical copies of the layers each anomaly's own scene run of record wrote; `isolation.json` holds the per-layer, pairwise, composed and source-composition checks.
- **Realized holes:** `layers/{HOLES_LAYER}` removes every declared hole face from its host's topology, with the host's normals, primvars and face subsets carried onto the kept faces and its hole list cleared; with hole lists the renderer let light through a cut film in some launches and not others.
- **Healthy root:** `healthy_scene.usda` sublayers `cameras.usda` over the same pinned stage.
- **Cameras:** `cameras.usda` and `views.json`, each anomaly's own source views renamed with its combined key.
- **Lighting:** the pinned scene's `/World/Environment` lighting variants with each anomaly's family preset in `lighting_presets.json`.
- **Thermal:** `thermal/hot_spots.json` and one radial profile per perforation hot spot, read by the LWIR chain.
- **Masks:** `masks/`, one per anomaly, footprint, preset and view; the matched captures stay in the run's attempt until it is sealed.

"""
    f"""## 2. Anomalies

- **Drawn:** {', '.join(f"{k} {t['family_class']}" for k, t in truths.items())}.
- **Not drawn:** {', '.join(f"{r['family_class']} ({r['reason'][:80]})" for r in not_drawn)}.

"""
    f"""## 3. Truth Access

- **Field:** `truth/simulator_truth.json` carries every drawn anomaly under `simulator_truth.damage_labels` and every not-drawn family under `not_applicable`, for supervision and evaluation only; no label reaches a sensor-conditioned input.
- **Fields carried:** each record's source run (attempt, job, mode, commit, scene and source key), approval state and gaps under `combined`, and per-capture, per-channel observability measured in this scene.

"""
    f"""## 4. Status

- **Content:** {CONTENT_LABEL}. The scene enters `jwst_anomaly_scenes` only after the CP5b review, once its records are sealed and its commit is on canonical main.
"""
)
(SCENE_ROOT / "README.md").write_text(readme, encoding="utf-8")
reproduce = scene_lib.reproduce_record(
    "jwst-inspect/jwst_inspect", commit,
    entry_point=f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && ROOT=$(python tools/allocate_attempt.py --study {STUDY} --experiment {EXPERIMENT} | tail -1) && sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:4 --cpus-per-task=8 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE={RUN_MODE},DT_COMBINED_SCENE_ATTEMPTS=<scene attempts>,DT_COMBINED_THERMAL_ATTEMPT=<CP3 attempt>,DT_COMBINED_LEAK_ATTEMPT=<leak attempt> sbatch/run_anomaly_scene_combined_v1.sbatch",
    environment=f"kernel jwst-dt from the shared Miniforge; Warp {wp.__version__}; Isaac Sim container {container.DEFAULT_IMAGE}; Python {sys.version.split()[0]}",
    inputs=[TARGET_STAGE, Path(camera_pin["file"])], run_record=f"slurm:{job_id}",
    extra={"run_mode": RUN_MODE, "attempt_id": ATTEMPT_ROOT.name, "scene_pin": {k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")},
     "scene_inputs": [{"experiment": by_label[lab]["provenance"]["experiment"], "attempt_id": by_label[lab]["provenance"]["attempt_id"], "job": by_label[lab]["provenance"]["slurm_job"], "mode": by_label[lab]["provenance"]["run_mode"],
                       "commit": by_label[lab]["provenance"]["commit"], "scene": by_label[lab]["scene"], "files": copied[lab]} for lab in drawn_labels],
     "thermal_input": {"attempt_id": attempt_id(THERMAL_ATTEMPT), "job": thermal_report["slurm_job"], "files": [{"name": "outputs/tables/reference_temperatures.parquet", "sha256": scene_lib.sha256_file(cp3_tables / "reference_temperatures.parquet")}]},
     "commit_state": "topic branch, unmerged" if not dirty else "dirty working tree", "publishable": False,
     "not_publishable_because": ([f"{RUN_MODE} mode"] if RUN_MODE != "full" else []) + ["source attempts are not sealed", "commit not on canonical main", "CP5b review pending (D-apmc5-301)"]})
scene_lib.write_json_atomic(SCENE_ROOT / "REPRODUCE.json", reproduce)
leaks = scene_lib.private_path_scan(SCENE_ROOT)
for name, found in leaks.items():
    print(f"[combined private path] file={name} paths={found[:3]}", flush=True)
manifest = scene_lib.write_manifest(SCENE_ROOT)
print(f"[combined package] readme={SCENE_ROOT / 'README.md'} reproduce={SCENE_ROOT / 'REPRODUCE.json'} private_path_files={len(leaks)} manifest={manifest['manifest']} files={manifest['files']} bytes={manifest['total_bytes']} manifest_sha256={manifest['manifest_sha256'][:12]}", flush=True)

# %% [markdown]
# ## 11. Results & Compute
# Summarise the anomalies with the numbers this run measured, estimate the full-mode wall time from this run's measured phases, plot compute across phases, and name the paths a restart or a reviewer opens first.

# %% [markdown]
# ### 11.1 Anomaly Table
# One row per anomaly: family, site, size, and per channel whether any capture of its views found it observable, beside the not-drawn rows.

# %%
# Build the anomaly table.
print('[anomaly_scene_combined_v1] Build the anomaly table', flush=True)
def any_true(frame: pd.DataFrame) -> str:
    """The share of measured captures in which a footprint was observable."""
    measured = frame[frame.status != "unsourced"] if "status" in frame else frame
    return f"{int(measured.observable.astype(bool).sum())}/{len(measured)}" if len(measured) else "unsourced"


anomaly_rows = []
for key, truth in tqdm(truths.items(), desc='anomaly_scene_combined_v1: Build the anomaly table', leave=False):
    rows_k = channel_table[channel_table.key == key]
    entry = {"key": key, "family": truth["family_class"], "source": f"{truth['combined']['source']['experiment']}:{truth['combined']['source']['anomaly_key']}", "host": truth["prim"],
             "site_world_m": [round(v, 4) for v in truth["centroid_world_m"]], "size_m": truth["characteristic_size_m"], "approval": f"{truth['combined']['approval']['state']} ({truth['combined']['approval']['decision']})",
             "gaps": len(truth["combined"]["gaps"])}
    for channel, group in rows_k.groupby(rows_k.channel.str.replace(r"camera_ev.*", "camera", regex=True)):
        entry[channel] = any_true(group)
    anomaly_rows.append(entry)
    if key in spot_of:
        lw = channel_table[(channel_table.key == key) & (channel_table.channel == "lwir")]
        anomaly_rows.append({"key": f"{key}-spot", "family": "thermal_anomaly", "source": f"sunshield_thermal_v1:{attempt_id(THERMAL_ATTEMPT)[-6:]}", "host": truth["footprints"]["deposit"]["prim"],
                             "site_world_m": [round(v, 4) for v in spot_of[key]["centre_world_m"]], "size_m": 2 * spot_of[key]["spot"]["r_half_m"],
                             "approval": f"{FAMILY_CFG['thermal_anomaly']['approval']['state']} ({FAMILY_CFG['thermal_anomaly']['approval']['decision']})", "gaps": len(FAMILY_CFG["thermal_anomaly"]["gaps"]), "lwir": any_true(lw)})
for row in not_drawn:
    anomaly_rows.append({"key": f"gid {row['global_anomaly_id']}", "family": row["family_class"], "source": (row.get("source") or {}).get("experiment") or (row.get("evidence") or {}).get("attempt_id"),
                         "host": None, "site_world_m": (row.get("source") or {}).get("centroid_world_m"), "size_m": (row.get("source") or {}).get("characteristic_size_m"), "approval": "not drawn", "gaps": len(row.get("gaps") or []),
                         "reason": row["reason"][:120]})
anomaly_table = pd.DataFrame(anomaly_rows)
anomaly_table.to_csv(TABLES / "anomaly_table.csv", index=False)
display(anomaly_table)

# %% [markdown]
# ### 11.2 Compute & Run Summary
# The full-mode estimate scales this run's measured render, observability and sensor phases by the ratio of full-mode to this run's capture views, and keeps every other phase as measured, because the presets are the only thing the mode changes.

# %%
# Stop the sampler, estimate full mode, draw the compute figure and write the run summary.
phase_clock["end"] = time.perf_counter()
order = list(phase_clock)
phase_s = {name: phase_clock[order[i + 1]] - phase_clock[name] for i, name in enumerate(order[:-1])}
views_now = sum(len(r) for r in capture_views.values())
views_full = sum(1 + sum(len(lighting_rows[k]) * len(views_of[k]) for k in family_preset if family_preset[k] == g) for _s in STATES for g in groups)
scaled = {"render", "observability", "sensor", "figures"}
estimate_s = sum(v * (views_full / views_now if k in scaled else 1.0) for k, v in phase_s.items())
full_estimate = {"capture_views_this_run": views_now, "capture_views_full": views_full, "phase_s": phase_s, "scaled_phases": sorted(scaled), "notebook_estimate_s": estimate_s,
                 "rule": "phases that loop over capture views scale by the view ratio; pins, inputs, isolation, composition, LWIR and packaging do not depend on the presets"}
print(f"[combined estimate] mode={RUN_MODE} views={views_now} full_views={views_full} phases_s={ {k: round(v, 1) for k, v in phase_s.items()} } full_mode_notebook_s={estimate_s:.0f}", flush=True)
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
summary = {"run_mode": RUN_MODE, "target": TARGET, "scene": str(SCENE_ROOT), "scene_pin": f"{scene_pin['deliverable']}@{scene_pin['version']}", "drawn": {k: t["combined"]["source"] for k, t in truths.items()},
           "not_drawn": [{k: r.get(k) for k in ("global_anomaly_id", "family_class", "reason", "decision")} for r in not_drawn], "selection": selection_rows, "isolation": isolation_rows, "holes": holes_check,
           "composed": {k: v for k, v in composed.items() if k != "changed_outside_declared"}, "source_composition_match": match_rows, "separation": separation.to_dict(orient="records"), "anomaly_table": anomaly_table.to_dict(orient="records"),
           "source_agreement": agreement.to_dict(orient="records"), "lwir_source_agreement": lwir_agreement.to_dict(orient="records"), "render_probe": str(PROBE / "render_probe.json"), "full_mode_estimate": full_estimate,
           "scene_manifest_sha256": manifest["manifest_sha256"], "private_path_files": sorted(leaks), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT), "commit": commit}
scene_lib.write_json_atomic(OUTPUT_ROOT / "run_summary.json", summary)
plt.show()
print(f"[combined paths] scene={SCENE_ROOT} roots={ {k: v.name for k, v in roots.items()} } truth={SCENE_ROOT / 'truth/simulator_truth.json'} layers={LAYER_ROOT} renders={RENDER_ROOT} tables={TABLES} summary={OUTPUT_ROOT / 'run_summary.json'}", flush=True)
print(f"[anomaly_scene_combined_v1 done] mode={RUN_MODE} drawn={list(truths)} not_drawn={[r['family_class'] for r in not_drawn]} composed={composed['status']} statuses={sorted(set(observability.status))} elapsed_s={summary['elapsed_s']}", flush=True)
if leaks:
    raise RuntimeError(f"the scene folder names private paths in {sorted(leaks)}")
