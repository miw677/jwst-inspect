# %% [markdown]
# # Material Ranges V1
#
# Materials and radiometry study, experiment `material_ranges_v1`, task card G1-05. This run measures the per-episode material randomization ranges handed to Group 2 before any data is generated with them. Every range of the two target specifications is resolved from its rule around the value the published release authored. Each endpoint then renders as a one-parameter override over the untouched release, under the release camera poses and calibrated exposures, and is compared with a nominal render and a repeat of it on the same device.
#
# The run answers three questions per endpoint. Does it keep every view that meets the exposure contract's clipping ceiling within it? How far does it move the specular-to-aluminium glare ratio against the render noise? How far does it move its own class's luminance? An endpoint that fails the render check gets a midpoint rung in the same run, and the adopted ranges record what the measurements allowed. Protocol `research/studies/materials_radiometry/protocols/material_ranges_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Ranges & Inputs](#3-ranges--inputs)
# - [4. Endpoint Layers](#4-endpoint-layers)
# - [5. Renders](#5-renders)
# - [6. Noise Floor](#6-noise-floor)
# - [7. Endpoint Verdicts](#7-endpoint-verdicts)
# - [8. Midpoint Rungs](#8-midpoint-rungs)
# - [9. Adopted Ranges](#9-adopted-ranges)
# - [10. Acceptance & Close-Out](#10-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness. CuPy carries the per-pixel statistics on the granted device.

# %%
# imports
import json  # reports, sidecars and records
import math  # log ratios and midpoints
import os  # environment knobs and attempt binding
import platform  # runtime identity
import shutil  # evicting a capture cache entry of a launch that did not start normally
import sys  # interpreter identity
import time  # wall-clock per phase
from pathlib import Path  # every path in this run
from types import SimpleNamespace  # one capture result per arm gathered from its preset launches

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import yaml  # range and materials specifications
from IPython.display import display  # dataframe display

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, glare, material_ranges, optics_v2, perf, renders, renderstage, report, run, spectral, telemetry  # harness

try:
    import cupy as cp  # device arrays for per-pixel statistics
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "material_ranges_v1"
STUDY = "materials_radiometry"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The captures run as container steps inside this allocation, and the notebook's own array work runs on the same granted device. A missing device stops the run here rather than moving per-pixel work to the host.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"), "helper_says": allocation.budget_from_helper()}]).T.rename(columns={0: "value"}))
DEVICE = bool(GRANTED.in_allocation and GRANTED.device_uuids and cp is not None)
xp = cp if DEVICE else np
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=DEVICE, array_module=xp.__name__)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt `tools/allocate_attempt.py` allocated for this experiment and seeds every library that takes a seed from the project seed.

# %%
# bind the run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
if DEVICE:
    cp.random.seed(run.PROJECT_SEED)
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler bound to the granted device
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid or 'host only'} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable, resolved from the common pipeline layer, the JWST target layer and this experiment's layer, then frozen. The Roman target's own clipping ceiling is read from its layer beside them. A reviewer changes any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve and freeze the configuration
COMMON_LAYER = TEAM_ROOT / "config" / "common" / "pipeline.yaml"
K = config.Registry(EXPERIMENT, [COMMON_LAYER, TEAM_ROOT / "config" / "targets" / "jwst" / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUN_MODE = K.run_mode
TARGETS = ("jwst", "roman")
SPEC_PATHS = {"jwst": K("RANGES_JWST_SPEC", "config/targets/jwst/material_ranges_v1.yaml", PKG_PATH), "roman": K("RANGES_ROMAN_SPEC", "config/targets/roman/material_ranges_v1.yaml", PKG_PATH)}
VIEWS_DIRS = {"jwst": K("RANGES_JWST_VIEWS_DIR", "/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders", config.as_path), "roman": K("RANGES_ROMAN_VIEWS_DIR", "/data/shared/assets/digital_twin/roman_inspect_scene_v0_2/validation_renders", config.as_path)}
CERTIFIED_TOLERANCE_PATH = K("RANGES_CERTIFIED_TOLERANCE", "/data/groups/digital_twin/records/runs/materials_radiometry/derivations/glare_gate_tolerance_v3.json", config.as_path)
TABLES_DIR = K("OPTICAL_CONSTANTS_DIR", "/data/shared/raw/env_lighting/optical_constants", config.as_path)
VARIANT_PRIM = K("RANGES_VARIANT_PRIM", "/World/Environment")
VARIANT_SET = K("RANGES_VARIANT_SET", "lighting")
VIEW_NAMES = K("RANGES_VIEW_NAMES", "", config.as_str_list, test=K("RANGES_VIEW_NAMES_TEST", "mirror_face_on,three_quarter_upper,sunshield_top", config.as_str_list))
PRESETS = K("RANGES_PRESETS", "", config.as_str_list, test=K("RANGES_PRESETS_TEST", "mirror_specular", config.as_str_list))
SWEEP = K("RANGES_PARAMETERS", "", config.as_str_list, test=K("RANGES_PARAMETERS_TEST", "jwst.gold_mirror.roughness,jwst.bus_surface.table,roman.silver_mirror.roughness", config.as_str_list))
WIDTH = K("RANGES_WIDTH", 1920, int, units="px")
HEIGHT = K("RANGES_HEIGHT", 1080, int, units="px")
TOTAL_SPP = K("RANGES_TOTAL_SPP", 128, int, test=K("RANGES_TOTAL_SPP_TEST", 16, int), units="samples")
CAPTURE_WORKERS = K("RANGES_CAPTURE_WORKERS", 4, int, test=K("RANGES_CAPTURE_WORKERS_TEST", 1, int), units="workers")
REQUIRED_MIB = K("RANGES_REQUIRED_MIB", 7700, int, units="MiB")
CAPTURE_TIMEOUT_S = K("RANGES_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
ANNOTATORS = K("RANGES_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
CACHE_ENABLED = K("RANGES_CACHE_ENABLED", True, config.as_bool, note="attempt-scoped capture cache so a resumed run reuses finished launches; each launch keys on its own output directory, so the repeat never hits the nominal")
CACHE_LINK = K("RANGES_CACHE_LINK", True, config.as_bool, note="a cache hit is hard-linked into the run directory rather than copied, so a resumed run adds no second copy of its renders to scratch")
LAYER_DIR = K("RANGES_LAYER_DIR", str(WORKSPACE / "layers"), config.as_path, note="attempt-scoped directory of the endpoint layers and composed stages; a resumed run reuses them after reading every override back, so its capture keys equal the first run's")
DETECT_RATIO = K("RANGES_DETECT_RATIO", 3.0, float, units="ratio")
ANCHOR_SPP = K("RANGES_ANCHOR_SPP", 512, int, test=K("RANGES_ANCHOR_SPP_TEST", 64, int), units="samples", note="the anchor arm's sample count, four times RANGES_TOTAL_SPP as in measured_optics_v2; it accumulates through --accumulate-total and its read-back is checked (MR-09)")
LIVE_MIN_LIT_VIEWS = K("RANGES_LIVE_MIN_LIT_VIEWS", 1, int, units="views", note="views besides the calibration view that must carry a lit subject in a launch rendered with the exposure probe off, so a stalled render cannot pass as a dark frame")
MIDPOINT_RUNG = K("RANGES_MIDPOINT_RUNG", True, config.as_bool)
MAX_WARMUP_S = K("RANGES_MAX_WARMUP_S", 60.0, float, units="s", note="the longest shader warm-up or stage load a launch may spend and still count as a normal start, the GLARE_TOL_MAX_SHADER_WARMUP_S rule of D-apmc5-041; a cold-start launch moves pixels")
DEGRADED_RELAUNCHES = K("RANGES_DEGRADED_RELAUNCHES", 1, int, units="relaunches", note="rounds in which a launch that did not start normally is evicted from the capture cache and rendered again")
REFUSAL_MARKER = K("RANGES_REFUSAL_MARKER", "exposure probe inconclusive", note="the capture failure by which the release exposure contract refuses a scene; on an endpoint arm it is a render-check failure of that endpoint")
SAMPLE_EPISODES = K("RANGES_SAMPLE_EPISODES", 64, int, units="episodes")
GLARE_MIN_GROUP_PIXELS = K("GLARE_MIN_GROUP_PIXELS", 1, int, units="pixels")
GLARE_UNLIT_QUANTA = K("GLARE_UNLIT_QUANTA", 1.0, float, units="quanta")
GLARE_MIN_PAIRS = K("GLARE_MIN_PAIRS_PER_STRATUM", 3, int, units="pairs")
GLARE_BOOTSTRAP_DRAWS = K("GLARE_TOL_BOOTSTRAP_DRAWS", 20000, int, units="draws")
GLARE_NUMERATOR = K("GLARE_NUMERATOR_CLASSES", "primary_mirror_segment", config.as_str_list)
GLARE_DENOMINATOR = K("GLARE_DENOMINATOR_CLASSES", "thermal_blanket,spacecraft_bus", config.as_str_list)
ROMAN_NUMERATOR = K("GLARE_ROMAN_NUMERATOR_CLASSES", "primary_mirror", config.as_str_list)
ROMAN_DENOMINATOR = K("GLARE_ROMAN_DENOMINATOR_CLASSES", "spacecraft_bus,optical_barrel", config.as_str_list)
BACKGROUND_CLASS = K("RANGES_BACKGROUND_CLASS", "BACKGROUND", note="the label capture writes on pixels outside the subject")
CIE_CMF_CSV = K("RANGES_CIE_CMF_CSV", "data/cie/CIE_xyz_1931_2deg.csv", PKG_PATH)
CIE_ILLUMINANT_CSV = K("RANGES_CIE_ILLUMINANT_CSV", "data/cie/CIE_std_illum_D65.csv", PKG_PATH)
# the exposure contract the release captures declared; the per-view time comes from each published capture
EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
EXPOSURE_LADDER = K("EXPOSURE_LADDER", "2.0,2e-9,1")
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
CONFIG_HASH = K.freeze()
K_ROMAN = config.Registry(f"{EXPERIMENT}_roman_layer", [COMMON_LAYER, TEAM_ROOT / "config" / "targets" / "roman" / "target.yaml"])
ROMAN_CLIPPED_MAX = K_ROMAN("EXPOSURE_CLIPPED_MAX", 0.25, float, units="fraction", note="the Roman layer's own clipping ceiling for its bimodal silver monolith")
K_ROMAN.freeze()
CLIPPED_MAX = {"jwst": EXPOSURE_CLIPPED_MAX, "roman": ROMAN_CLIPPED_MAX}
display(pd.DataFrame(K.rows() + K_ROMAN.rows()))
UNLIT_FLOOR = GLARE_UNLIT_QUANTA * glare.linear_quantum()
GROUPS = {"jwst": {"gold": GLARE_NUMERATOR, "aluminium": GLARE_DENOMINATOR}, "roman": {"silver": ROMAN_NUMERATOR, "aluminium": ROMAN_DENOMINATOR}}
GLARE_KW = {"unlit_floor": UNLIT_FLOOR, "min_group_pixels": GLARE_MIN_GROUP_PIXELS, "min_pairs_per_stratum": GLARE_MIN_PAIRS}
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} spp={TOTAL_SPP} anchor_spp={ANCHOR_SPP} workers={CAPTURE_WORKERS} presets={PRESETS or 'all'} views={VIEW_NAMES or 'all'} sweep={SWEEP or 'all'} clipped_max={CLIPPED_MAX} detect_ratio={DETECT_RATIO}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory under the attempt so every table, figure, layer and render registers against one run id.

# %%
# open the run this experiment writes through
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("renders", "usd"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')}")

# %% [markdown]
# ## 3. Ranges & Inputs
#
# ### 3.1 Resolved Ranges
#
# Both specifications are resolved from their rules with this run's environment, validated, and every nominal is read back from its release: roughness and strength exactly, a table's integrated colour against the authored colour. A problem stops the run here.

# %%
# resolve, validate and display every range of both targets
SAMPLER.set_phase("ranges")
stage = report.start("RANGES", jwst=str(SPEC_PATHS["jwst"]), roman=str(SPEC_PATHS["roman"]), tables=str(TABLES_DIR))
CMF = spectral.load_cmf(CIE_CMF_CSV)
ILLUMINANT = spectral.load_illuminant(CIE_ILLUMINANT_CSV)
SPECS, MATERIALS, RESOLVED, RANGE_PROBLEMS, RELEASE = {}, {}, {}, {}, {}
for target in report.track(stage, TARGETS, total=len(TARGETS)):
    SPECS[target] = material_ranges.load(SPEC_PATHS[target])
    MATERIALS[target] = yaml.safe_load((TEAM_ROOT / SPECS[target]["materials"]).read_text(encoding="utf-8"))
    RELEASE[target] = Path(SPECS[target]["release_stage"])
    RESOLVED[target] = material_ranges.resolve(SPECS[target], MATERIALS[target], TABLES_DIR)
    RANGE_PROBLEMS[target] = material_ranges.validate(SPECS[target], MATERIALS[target], RESOLVED[target], TABLES_DIR, stage_path=RELEASE[target], cmf=CMF, illuminant=ILLUMINANT)
    stage.step(target=target, parameters=len(RESOLVED[target]), problems=len(RANGE_PROBLEMS[target]), release=RELEASE[target].name)
RANGES_TABLE = pd.DataFrame([item.row() for target in TARGETS for item in RESOLVED[target]])
display(RANGES_TABLE[["target", "family", "parameter", "knob", "semantic_class", "shader_input", "distribution", "nominal", "lower", "upper", "candidates", "basis", "fixed", "notes"]])
RANGES_PATH = RUN.write_text(RUN.dir("reports") / "ranges_resolved.csv", RANGES_TABLE.to_csv(index=False), role="table")
stage.done("MEASURED", parameters=len(RANGES_TABLE), problems=sum(len(v) for v in RANGE_PROBLEMS.values()), table=RANGES_PATH.name)
if any(RANGE_PROBLEMS.values()):
    raise RuntimeError(f"range specifications carry problems: {RANGE_PROBLEMS}")

# %% [markdown]
# ### 3.2 Table Colours
#
# The linear colour every candidate table integrates to through the chain the release authored with, with the fraction of the visible band a table extrapolates by clamping its endpoint.

# %%
# integrate every candidate table and record its extrapolated fraction
stage = report.start("TABLE COLOURS", tables_dir=str(TABLES_DIR))
colour_rows = []
for name in sorted({c for target in TARGETS for item in RESOLVED[target] for c in item.candidates}):
    colour = material_ranges.table_colour(name, TABLES_DIR, CMF, ILLUMINANT)
    colour_rows.append({"table": name, "r": colour["rgb_linear"][0], "g": colour["rgb_linear"][1], "b": colour["rgb_linear"][2], "luminance_Y": colour["xyz"][1], "extrapolated_fraction": colour["extrapolated_fraction"], "clipped_high": colour["clipped_high"], "sha256": run.sha256_file(TABLES_DIR / f"{name}.yml")[:16]})
    stage.step(table=name, extrapolated=round(colour["extrapolated_fraction"], 4))
TABLE_COLOURS = pd.DataFrame(colour_rows)
display(TABLE_COLOURS)
TABLE_COLOURS_PATH = RUN.write_text(RUN.dir("reports") / "table_colours.csv", TABLE_COLOURS.to_csv(index=False), role="table")
stage.done("MEASURED", tables=len(TABLE_COLOURS), table=TABLE_COLOURS_PATH.name)

# %% [markdown]
# ### 3.3 Release Views & Exposure
#
# The published capture reports supply every camera pose and the calibrated exposure time of each preset. Each view selects its preset through the lighting variant. The exposure contract of each report is checked against the frozen knobs before anything renders.

# %%
# read the published views and check their exposure contract matches this run's knobs
def release_views(views_dir: Path, names: list[str], presets: list[str], stage) -> tuple[list[dict], pd.DataFrame, dict[str, str]]:
    """The published views of the selected presets under a validation directory, named preset__view, and each preset's calibration view."""
    views, rows, calibration = [], [], {}
    for report_path in sorted(views_dir.glob("*/capture_report.json")):
        preset = report_path.parent.name
        if presets and preset not in presets:
            continue
        payload = renders.read_capture_report(report_path)
        calibration[preset] = f"{preset}__{payload['exposure']['calibration_view']}"
        for capture in payload["captures"]:
            # the calibration view always renders, because the exposure probe meters it
            if names and capture["view"] not in names and capture["view"] != payload["exposure"]["calibration_view"]:
                continue
            exposure_block = capture["exposure"]
            mismatch = {key: (exposure_block[key], expected) for key, expected in (("tonemap_op", EXPOSURE_TONEMAP_OP), ("film_iso", EXPOSURE_FILM_ISO), ("f_number", EXPOSURE_F_NUMBER), ("responsivity", EXPOSURE_RESPONSIVITY), ("srgb_to_gamma", EXPOSURE_SRGB_TO_GAMMA)) if exposure_block[key] != expected}
            if mismatch or bool(capture["denoiser"]) != RENDER_DENOISER or capture["renderer"] != "PathTracing":
                raise RuntimeError(f"{report_path} view {capture['view']} was rendered under a different contract: {mismatch} denoiser={capture['denoiser']} renderer={capture['renderer']}")
            view = {"name": f"{preset}__{capture['view']}", "position": capture["position"], "look_at": capture["look_at"], "exposure_time_s": float(exposure_block["exposure_time_s"]), "focal_length_mm": float(capture["focal_length_mm"]), "horizontal_aperture_mm": float(capture["horizontal_aperture_mm"]), "variant": {"set": VARIANT_SET, "selection": preset}}
            if capture.get("up"):
                view["up"] = capture["up"]
            views.append(view)
            rows.append({"preset": preset, "view": capture["view"], "exposure_time_s": view["exposure_time_s"], "total_spp": capture["total_spp"], "px": f"{capture['width']}x{capture['height']}"})
        stage.step(root=views_dir.parent.name, preset=preset, views=sum(1 for v in views if v["variant"]["selection"] == preset))
    if not views:
        raise RuntimeError(f"no published views under {views_dir} match presets={presets or 'all'} names={names or 'all'}")
    return views, pd.DataFrame(rows), calibration

stage = report.start("VIEWS", presets=",".join(PRESETS) or "all", names=",".join(VIEW_NAMES) or "all")
VIEWS, VIEW_TABLES, CALIBRATION_VIEWS = {}, {}, {}
for target in TARGETS:
    VIEWS[target], VIEW_TABLES[target], CALIBRATION_VIEWS[target] = release_views(VIEWS_DIRS[target], VIEW_NAMES, PRESETS, stage)
    display(VIEW_TABLES[target].groupby("preset", as_index=False).agg(views=("view", "count"), exposure_time_s=("exposure_time_s", "first"), total_spp=("total_spp", "first"), px=("px", "first")).assign(target=target))
stage.done("MEASURED", **{f"{t}_views": len(VIEWS[t]) for t in TARGETS}, calibration=json.dumps(CALIBRATION_VIEWS))

# %% [markdown]
# ### 3.4 Certified Tolerance
#
# The release gate's certified glare tolerance is reported beside the run's own repeat floor. It is read only.

# %%
# read the certified release-gate tolerance
CERTIFIED = json.loads(CERTIFIED_TOLERANCE_PATH.read_text(encoding="utf-8"))
CERTIFIED_TOL = float(CERTIFIED["tolerance_stops"])
print(f"[CERTIFIED] record={CERTIFIED_TOLERANCE_PATH} sha256={run.sha256_file(CERTIFIED_TOLERANCE_PATH)[:16]} tolerance_stops={CERTIFIED_TOL:.6g} keys={sorted(CERTIFIED)[:8]}")

# %% [markdown]
# ## 4. Endpoint Layers
#
# ### 4.1 One Layer Per Endpoint
#
# Each endpoint changes one shader input on the release through an `over` opinion in its own layer, composed over the untouched package. Every override is read back through composition before anything renders. A fixed parameter has no endpoint.

# %%
# author one override layer and composed stage per endpoint and read every override back
SAMPLER.set_phase("layers")
def arm_id(target: str, item, label: str) -> str:
    """The arm name of one endpoint."""
    return f"{target}-{item.family}-{item.parameter}-{label}"

def endpoint_arm(target: str, item, label: str, value) -> tuple[str, dict, list[dict]]:
    """Author, compose and verify one endpoint's layer; return its arm entry and read-back rows."""
    name = arm_id(target, item, label)
    item_override = material_ranges.override(item, value, TABLES_DIR, CMF, ILLUMINANT)
    layer, composed = LAYER_DIR / f"{name}.usda", LAYER_DIR / f"{name}__stage.usda"
    if layer.is_file() and composed.is_file():
        # a resumed run keeps the attempt's layer bytes, and verify refuses one whose override differs from this value
        print(f"[LAYER resume] arm={name} layer={layer} sha256={run.sha256_file(layer)[:16]}", flush=True)
    else:
        layer = optics_v2.author_layer(layer, [item_override], documentation=f"{EXPERIMENT} endpoint {name}, attempt {ATTEMPT['attempt_id']}; composes over {RELEASE[target]}")
        composed = optics_v2.compose_stage(composed, RELEASE[target], [layer])
    checked = optics_v2.verify(composed, [item_override])
    RUN.register(layer, role="usd")
    RUN.register(composed, role="usd")
    arm = {"target": target, "stage": composed, "views": VIEWS[target], "family": item.family, "parameter": item.parameter, "label": label, "value": value, "item": item, "spp": TOTAL_SPP, "extra_flags": []}
    return name, arm, [{"arm": name, **row} for row in checked]

SWEPT = {target: [item for item in RESOLVED[target] if not SWEEP or f"{target}.{item.family}.{item.parameter}" in SWEEP] for target in TARGETS}
ARMS, LAYER_ROWS = {}, []
stage = report.start("ENDPOINT LAYERS", **{t: sum(len(i.endpoints()) for i in SWEPT[t]) for t in TARGETS})
for target in TARGETS:
    for role in ("nominal", "repeat"):
        ARMS[f"{target}-{role}"] = {"target": target, "stage": RELEASE[target], "views": VIEWS[target], "family": "", "parameter": "", "label": role, "value": None, "item": None, "spp": TOTAL_SPP, "extra_flags": []}
    # the anchor accumulates the release at a multiple of the sample count, so its difference from the nominal carries the sampling noise a repeat of one configuration cannot see
    ARMS[f"{target}-anchor"] = {"target": target, "stage": RELEASE[target], "views": VIEWS[target], "family": "", "parameter": "", "label": "anchor", "value": None, "item": None, "spp": ANCHOR_SPP, "extra_flags": ["--accumulate-total"]}
    for item in report.track(stage, SWEPT[target], total=len(SWEPT[target])):
        for label, value in item.endpoints():
            name, arm, rows = endpoint_arm(target, item, label, value)
            ARMS[name] = arm
            LAYER_ROWS.extend({**row, "value": value} for row in rows)
LAYERS = pd.DataFrame(LAYER_ROWS)
display(LAYERS)
LAYERS_PATH = RUN.write_text(RUN.dir("reports") / "endpoint_layers.csv", LAYERS.to_csv(index=False), role="table")
stage.done("MEASURED", arms=len(ARMS), endpoint_layers=len(LAYERS), resolved=int(LAYERS["resolved"].sum()) if len(LAYERS) else 0, table=LAYERS_PATH.name)

# %% [markdown]
# ## 5. Renders
#
# ### 5.1 Arms, Plan & Budget
#
# Every arm renders the same named views at the same exposure on the same device. The budget is asserted before the first capture; a shortfall blocks this section and never trims views, samples or resolution.

# %%
# declare the plan and assert the allocation carries the configured concurrency
SAMPLER.set_phase("render_plan")
PLAN = pd.DataFrame([{"arm": name, "target": arm["target"], "family": arm["family"], "parameter": arm["parameter"], "label": arm["label"], "value": arm["value"], "spp": arm["spp"], "views": len(arm["views"]), "presets": len({v["variant"]["selection"] for v in arm["views"]})} for name, arm in ARMS.items()])
display(PLAN)
RENDER_BLOCKER = ""
try:
    allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} concurrent material-range capture(s) at {WIDTH}x{HEIGHT}")
except allocation.AllocationError as exc:
    RENDER_BLOCKER = str(exc)
print(f"[PLAN] arms={len(ARMS)} launches={int(PLAN['presets'].sum())} frames={int(PLAN['views'].sum())} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB * CAPTURE_WORKERS} granted_mib={GRANTED.budget_mib} blocker={RENDER_BLOCKER or 'none'}")

# %% [markdown]
# ### 5.2 Lane Warm-Up
#
# Every launch of one target shares a warm Kit shader cache per capture worker lane, so no measured launch compiles its shaders from cold. A launch that starts from a cold cache spends minutes in shader warm-up or stage load and moves pixels (D-apmc5-041). Before any measured capture, each lane renders every preset's calibration view of each target once; these warm-up renders are discarded.

# %%
# warm each worker lane's shader cache on every target before any measured launch
SAMPLER.set_phase("warmup")
def start_spans(report_payload: dict) -> dict[str, float | None]:
    """Seconds one launch spent in its shader warm-up and stage load NVTX ranges."""
    spans = {row["range"]: float(row["total_s"]) for row in (report_payload.get("nvtx") or [])}
    return {"shader_warmup_s": spans.get("shader_warmup"), "stage_load_s": spans.get("stage_load")}

def normal_start(spans: dict[str, float | None]) -> bool:
    """A launch started normally when both start ranges were recorded and neither exceeded the ceiling."""
    return all(value is not None and value <= MAX_WARMUP_S for value in spans.values())

WARMUP_ROWS = []
stage = report.start("LANE WARMUP", targets=len(TARGETS), lanes=CAPTURE_WORKERS, max_warmup_s=MAX_WARMUP_S)
for target in report.track(stage, TARGETS, total=len(TARGETS)):
    calibration = [view for view in VIEWS[target] if view["name"] in set(CALIBRATION_VIEWS[target].values())]
    knobs = {**K.values(), "EXPOSURE_CLIPPED_MAX": CLIPPED_MAX[target]}
    # as many warm-up launches as lanes run at once, so each takes a distinct lane
    warmups = {f"warmup-{target}-{lane}": {
        "name": f"ranges_warmup_{target}_{lane}", "stage_path": RELEASE[target], "views": calibration, "out_dir": RUN.dir("renders") / "warmup" / f"{target}_{lane}", "log_path": RUN.dir("logs") / f"warmup_{target}_{lane}.log",
        "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": knobs, "exposure_mode": "fixed", "exposure_time_s": float(calibration[0]["exposure_time_s"]), "calibration_view": calibration[0]["name"],
        "annotators": ANNOTATORS, "timeout_s": CAPTURE_TIMEOUT_S, "cache": None, "extra_flags": ["--variant-prim", VARIANT_PRIM], "cache_family": f"ranges_{target}",
    } for lane in range(CAPTURE_WORKERS)}
    for key, result in renderstage.capture_many(warmups, workers=CAPTURE_WORKERS).items():
        WARMUP_ROWS.append({"launch": key, "target": target, "status": result.status, "elapsed_s": round(result.elapsed_s, 1), **start_spans(result.report)})
WARMUP = pd.DataFrame(WARMUP_ROWS)
display(WARMUP)
WARMUP_PATH = RUN.write_text(RUN.dir("reports") / "lane_warmup.csv", WARMUP.to_csv(index=False), role="table")
stage.done("MEASURED", launches=len(WARMUP), measured=int((WARMUP["status"] == "MEASURED").sum()), table=WARMUP_PATH.name)

# %% [markdown]
# ### 5.3 Capture
#
# One Kit launch per arm and lighting preset, with the exposure probe on the view each preset's published capture metered, the contract the release captures use. Each arm's preset launches are gathered into one directory by link. The repeat is a separate launch of the identical configuration, and the anchor a launch of the release that accumulates a multiple of the sample count. An endpoint launch the exposure probe refuses renders again with the probe off: the nominal and the repeat already prove that exposure responds on each view, so the render check decides the endpoint, and a liveness check below refuses a probe-off launch whose views carry no lit subject. The capture cache lives inside this attempt, so a resumed run reuses finished launches and reports them as cached. A launch that did not start normally is evicted from the capture cache and rendered again.

# %%
# render every arm as an in-allocation container step
SAMPLER.set_phase("capture")
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED, link=CACHE_LINK)
START_ROWS, PROBE_OFF_ROWS = [], []

def capture_arms(arms: dict[str, dict]) -> dict[str, SimpleNamespace]:
    """Render every arm, one launch per preset, relaunch any that did not start normally, and gather each arm's views into one directory."""
    requests, owners = {}, {}
    for name, spec in arms.items():
        knobs = {**K.values(), "EXPOSURE_CLIPPED_MAX": CLIPPED_MAX[spec["target"]]}
        for preset in sorted({view["variant"]["selection"] for view in spec["views"]}):
            views = [view for view in spec["views"] if view["variant"]["selection"] == preset]
            calibration = CALIBRATION_VIEWS[spec["target"]][preset]
            if calibration not in {view["name"] for view in views}:
                raise RuntimeError(f"arm {name} preset {preset} does not carry its calibration view {calibration}")
            owners[f"{name}__{preset}"] = name
            requests[f"{name}__{preset}"] = {
                "name": f"ranges_{name}_{preset}", "stage_path": spec["stage"], "views": views, "out_dir": RUN.dir("renders") / "launches" / f"{name}__{preset}", "log_path": RUN.dir("logs") / f"capture_{name}_{preset}.log",
                "width": WIDTH, "height": HEIGHT, "total_spp": spec["spp"], "knobs": knobs, "exposure_mode": "fixed", "exposure_time_s": float(views[0]["exposure_time_s"]), "calibration_view": calibration,
                "annotators": ANNOTATORS, "timeout_s": CAPTURE_TIMEOUT_S, "cache": CACHE, "extra_flags": ["--variant-prim", VARIANT_PRIM, *spec["extra_flags"]], "cache_family": f"ranges_{spec['target']}",
            }
    launches = renderstage.capture_many(requests, workers=CAPTURE_WORKERS)
    # an endpoint launch the exposure probe refused renders again with the probe off; the nominal and repeat keep the probe, and the render check decides the endpoint
    probe_refused = [key for key, launch in launches.items() if not launch.ok and arms[owners[key]]["item"] is not None and REFUSAL_MARKER in str(launch.report.get("failure") or "")]
    for key in probe_refused:
        PROBE_OFF_ROWS.append({"launch": key, "arm": owners[key], "probe_failure": str(launches[key].report.get("failure") or "")[:400]})
        requests[key] = {**requests[key], "extra_flags": [*requests[key]["extra_flags"], "--no-exposure-probe"]}
    if probe_refused:
        print(f"[CAPTURE probe-off] launches={len(probe_refused)} names={','.join(probe_refused)} marker={REFUSAL_MARKER!r}", flush=True)
        launches.update(renderstage.capture_many({key: requests[key] for key in probe_refused}, workers=CAPTURE_WORKERS))
    relaunched: dict[str, int] = {}
    for round_index in range(DEGRADED_RELAUNCHES):
        degraded = [key for key, launch in launches.items() if launch.ok and not normal_start(start_spans(launch.report))]
        if not degraded:
            break
        print(f"[CAPTURE degraded] round={round_index + 1}/{DEGRADED_RELAUNCHES} launches={len(degraded)} names={','.join(degraded)} max_warmup_s={MAX_WARMUP_S}", flush=True)
        for key in degraded:
            entry = CACHE.root / launches[key].cache_key[: cache.KEY_PREFIX_CHARS]
            if launches[key].cache_key and entry.is_dir():
                shutil.rmtree(entry)
                print(f"[CACHE evict] key={launches[key].cache_key[:16]} launch={key} path={entry} reason=abnormal_start", flush=True)
            relaunched[key] = relaunched.get(key, 0) + 1
        launches.update(renderstage.capture_many({key: requests[key] for key in degraded}, workers=CAPTURE_WORKERS))
    for key, launch in launches.items():
        spans = start_spans(launch.report)
        START_ROWS.append({"launch": key, "arm": owners[key], "status": launch.status, "relaunched": relaunched.get(key, 0), **spans, "normal_start": normal_start(spans)})
    results = {}
    stage = report.start("GATHER", arms=len(arms), launches=len(launches))
    for name in report.track(stage, list(arms), total=len(arms)):
        merged = RUN.dir("renders") / name
        merged.mkdir(parents=True, exist_ok=True)
        mine = [launches[key] for key, owner in owners.items() if owner == name]
        for launch in mine:
            for artifact in launch.out_dir.iterdir():
                if artifact.name not in ("capture_report.json", "views.json", "kit_contract.json") and not (merged / artifact.name).exists():
                    (merged / artifact.name).symlink_to(artifact)
        failed = [launch for launch in mine if not launch.ok]
        # the release exposure contract refusing an endpoint is a measurement of that endpoint, never of a nominal or repeat arm
        refusal = "; ".join(str(launch.report.get("failure") or "") for launch in failed if REFUSAL_MARKER in str(launch.report.get("failure") or ""))
        refused = bool(failed) and arms[name]["item"] is not None and all(REFUSAL_MARKER in str(launch.report.get("failure") or "") for launch in failed)
        results[name] = SimpleNamespace(
            status="MEASURED" if not failed else ("REFUSED" if refused else "FAILED"), ok=not failed or refused, refused=refused, refusal=refusal, out_dir=merged, elapsed_s=sum(launch.elapsed_s for launch in mine), cached=sum(launch.status == "CACHED" for launch in mine),
            reason="; ".join(str(launch.reason) for launch in failed) or None, log_path=(failed[0] if failed else mine[0]).log_path,
            report={"views": sum(launch.report.get("views", 0) for launch in mine), "launches": len(mine), "captures": [c for launch in mine for c in launch.report.get("captures", [])], "memory_peak": {"peak_delta_since_start_mib": max(float((launch.report.get("memory_peak") or {}).get("peak_delta_since_start_mib", float("nan"))) for launch in mine), "peak_process_mib": max(float((launch.report.get("memory_peak") or {}).get("peak_process_mib", float("nan"))) for launch in mine)}},
        )
        print(f"[CAPTURE arm] arm={name} launches={len(mine)} cached={results[name].cached} views={results[name].report['views']} ok={results[name].ok} elapsed_s={results[name].elapsed_s:.1f}", flush=True)
    stage.done("MEASURED", arms=len(results), failed=",".join(n for n, r in results.items() if not r.ok) or "none")
    return results

RESULTS = {}
if RENDER_BLOCKER:
    report.blocked("CAPTURE", "admission_failed", detail=RENDER_BLOCKER)
else:
    RESULTS.update(capture_arms(ARMS))
CAPTURE_TABLE = pd.DataFrame([{"arm": name, "status": res.status, "views": res.report.get("views", 0), "cached_launches": res.cached, "elapsed_s": round(res.elapsed_s, 1), "reason": res.reason or "", "log": str(res.log_path or "")} for name, res in RESULTS.items()])
display(CAPTURE_TABLE)
FAILED_ARMS = [name for name, res in RESULTS.items() if not res.ok]
REFUSED_ARMS = [name for name, res in RESULTS.items() if res.refused]
print(f"[CAPTURE refused] arms={REFUSED_ARMS or 'none'} marker={REFUSAL_MARKER!r}")
STARTS = pd.DataFrame(START_ROWS)
display(STARTS.describe(include="all").T[["count", "mean", "max"]] if len(STARTS) else STARTS)
STARTS_PATH = RUN.write_text(RUN.dir("reports") / "launch_starts.csv", STARTS.to_csv(index=False), role="table")
print(f"[CAPTURE] arms={len(RESULTS)} ok={sum(r.ok for r in RESULTS.values())} failed={FAILED_ARMS or 'none'} launches={len(STARTS)} abnormal_starts={int((~STARTS['normal_start']).sum()) if len(STARTS) else 0} relaunched={int(STARTS['relaunched'].sum()) if len(STARTS) else 0} shader_warmup_max_s={STARTS['shader_warmup_s'].max() if len(STARTS) else 'n/a'} stage_load_max_s={STARTS['stage_load_s'].max() if len(STARTS) else 'n/a'} table={STARTS_PATH.name}")
if RENDER_BLOCKER or FAILED_ARMS:
    raise RuntimeError(f"material-range captures did not complete: blocker={RENDER_BLOCKER or 'none'} failed={FAILED_ARMS}; see the capture logs above")

# %% [markdown]
# ### 5.4 Buffers & Per-Class Statistics
#
# Every view of every arm must carry its sidecar, every requested buffer and the published camera. Per-class pixel counts, linear-light means and clipped fractions are computed on the device from the rgb and semantic buffers.

# %%
# load every view, check its buffers and camera, and compute per-class statistics on the device
SAMPLER.set_phase("statistics")
REQUIRED_BUFFERS = set(ANNOTATORS.split(","))

def arm_statistics(names: list[str]) -> tuple[list[dict], list[dict], list[dict]]:
    """Per-class rows, buffer completeness and camera drift for the named arms."""
    stat_rows, completeness, drift_rows = [], [], []
    stage = report.start("STATISTICS", arms=len(names), device=DEVICE)
    for name in report.track(stage, names, total=len(names)):
        spec = ARMS[name]
        for view in spec["views"]:
            loaded = renders.load_view(RESULTS[name].out_dir, view["name"])
            rendered = loaded["sidecar"]
            drift = {key: (rendered.get(key), view[key]) for key in ("focal_length_mm", "horizontal_aperture_mm") if not np.isclose(float(rendered.get(key, np.nan)), view[key])}
            drift.update({key: (rendered.get(key), view[key]) for key in ("position", "look_at") if not np.allclose(rendered.get(key), view[key])})
            if drift:
                drift_rows.append({"arm": name, "view": view["name"], **{k: str(v) for k, v in drift.items()}})
            present = set(loaded["arrays"])
            completeness.append({"arm": name, "view": view["name"], "buffers": len(present), "missing": ",".join(sorted(REQUIRED_BUFFERS - present))})
            labels = ((loaded["labels"] or {}).get("annotators") or {}).get("semantic_segmentation") or {}
            linear_valid = int(rendered["exposure"]["tonemap_op"]) == 1
            preset, view_name = view["name"].split("__", 1)
            for row in glare.class_means(xp.asarray(loaded["arrays"]["rgb"]), xp.asarray(loaded["arrays"]["semantic_segmentation"]), labels.get("idToLabels", {}), linear_valid=linear_valid, xp=xp):
                stat_rows.append({"arm": name, "target": spec["target"], "render": f"{preset}/{view_name}", **row})
    stage.done("MEASURED", rows=len(stat_rows), views=len(completeness), drift=len(drift_rows))
    return stat_rows, completeness, drift_rows

rows, COMPLETENESS_ROWS, DRIFT_ROWS = arm_statistics([name for name in ARMS if not RESULTS[name].refused])
STATS = pd.DataFrame(rows)
COMPLETENESS = pd.DataFrame(COMPLETENESS_ROWS)
if DRIFT_ROWS:
    display(pd.DataFrame(DRIFT_ROWS))
    raise RuntimeError(f"{len(DRIFT_ROWS)} rendered views do not carry the published camera; the comparison would mix fields of view")
display(COMPLETENESS.groupby("arm", as_index=False).agg(views=("view", "count"), incomplete=("missing", lambda s: int((s != "").sum()))))
STATS_PATH = RUN.write_text(RUN.dir("reports") / "class_statistics.csv", STATS.to_csv(index=False), role="table")
print(f"[STATISTICS] rows={len(STATS)} views={len(COMPLETENESS)} incomplete={int((COMPLETENESS['missing'] != '').sum())} camera=published table={STATS_PATH.name}")

def probe_off_liveness() -> pd.DataFrame:
    """For every launch rendered with the exposure probe off, the views besides its calibration view that carry a lit subject, refused below the knob."""
    rows = []
    for entry in PROBE_OFF_ROWS:
        name, preset = entry["launch"].rsplit("__", 1)
        calibration = f"{preset}/{CALIBRATION_VIEWS[ARMS[name]['target']][preset].split('__', 1)[1]}"
        frame = STATS[(STATS["arm"] == name) & STATS["render"].str.startswith(f"{preset}/") & (STATS["class"] != BACKGROUND_CLASS) & (STATS["pixels"] > 0)]
        lit = sorted(set(frame.loc[frame["mean_linear"].astype(float) > UNLIT_FLOOR, "render"]) - {calibration})
        rows.append({**entry, "views": int(frame["render"].nunique()), "lit_views_besides_calibration": len(lit), "required": LIVE_MIN_LIT_VIEWS, "live": len(lit) >= LIVE_MIN_LIT_VIEWS})
    table = pd.DataFrame(rows, columns=["launch", "arm", "probe_failure", "views", "lit_views_besides_calibration", "required", "live"])
    RUN.write_text(RUN.dir("reports") / "probe_off_launches.csv", table.to_csv(index=False), role="table")
    stalled = table[~table["live"].astype(bool)] if len(table) else table
    print(f"[PROBE OFF] launches={len(table)} live={int(table['live'].sum()) if len(table) else 0} min_lit_views={LIVE_MIN_LIT_VIEWS} unlit_floor={UNLIT_FLOOR:.3g}", flush=True)
    if len(stalled):
        raise RuntimeError(f"probe-off launches carry no lit subject besides their calibration view, so a stalled render cannot be told from a dark frame: {stalled.to_dict('records')}")
    return table

PROBE_OFF = probe_off_liveness()
display(PROBE_OFF)

# %% [markdown]
# ## 6. Noise Floor
#
# ### 6.1 Repeat Against Nominal
#
# The repeat and the anchor are each paired render by render against the nominal. The repeat measures run-to-run nondeterminism of one configuration; the anchor, which accumulates a multiple of the sample count, measures the sampling noise that differs between two scenes. Each glare stratum floor is the larger of the two arms' floors (each the larger of the absolute stratum median and its bootstrap standard error), and each per-view class and saturation floor the larger of their changes there. They are written before any endpoint is compared, with the anchor's accumulated sample count read back from the renderer.

# %%
# measure the repeat's glare floor, class floor and saturation spread per target and write them first
SAMPLER.set_phase("noise_floor")
def arm_stats(name: str) -> list[dict]:
    """The per-class rows of one arm in the shape the glare estimator reads."""
    return STATS[STATS["arm"] == name][["render", "class", "pixels", "mean_linear", "mean_display"]].to_dict(orient="records")

def subject_clipped(name: str) -> pd.Series:
    """Pixel-weighted clipped fraction of the labelled subject per render of one arm."""
    frame = STATS[(STATS["arm"] == name) & (STATS["class"] != BACKGROUND_CLASS)]
    sums = frame.assign(clipped=frame["clipped_fraction"] * frame["pixels"]).groupby("render")[["clipped", "pixels"]].sum()
    return sums["clipped"] / sums["pixels"].clip(lower=1)

def class_means_of(name: str, klass: str) -> pd.Series:
    """Mean linear luminance of one class per render of one arm."""
    frame = STATS[(STATS["arm"] == name) & (STATS["class"] == klass)]
    return frame.set_index("render")["mean_linear"].astype(float)

# the anchor's frames count only at the sample count they actually accumulated, as the renderer reads it back
ANCHOR_ACCUMULATION = pd.DataFrame([{"arm": name, "view": view["name"], **{key: json.loads((RESULTS[name].out_dir / f"{view['name']}.sidecar.json").read_text(encoding="utf-8"))["accumulation"][key] for key in ("requested_spp", "per_iteration_spp", "total_spp_limit", "clamp_spp_limit", "effective_spp")}} for name in ARMS if ARMS[name]["label"] == "anchor" for view in ARMS[name]["views"]])
ANCHOR_EFFECTIVE_SPP = int(ANCHOR_ACCUMULATION["effective_spp"].min())
ANCHOR_ACCUMULATION_PATH = RUN.write_text(RUN.dir("reports") / "anchor_accumulation.csv", ANCHOR_ACCUMULATION.to_csv(index=False), role="table")
print(f"[ANCHOR samples] requested_spp={ANCHOR_SPP} effective_spp_min={ANCHOR_EFFECTIVE_SPP} views={len(ANCHOR_ACCUMULATION)} table={ANCHOR_ACCUMULATION_PATH.name}", flush=True)
NOISE, ANCHOR_NOISE, REPEAT_FLOORS, ANCHOR_FLOORS, FLOORS, CLIP_SPREAD = {}, {}, {}, {}, {}, {}
stage = report.start("NOISE", targets=len(TARGETS), draws=GLARE_BOOTSTRAP_DRAWS, seed=run.PROJECT_SEED, anchor_spp=ANCHOR_SPP)
for target in report.track(stage, TARGETS, total=len(TARGETS)):
    NOISE[target] = glare.stratified_ratio_check(arm_stats(f"{target}-repeat"), GROUPS[target], arm_stats(f"{target}-nominal"), tolerance_stops=CERTIFIED_TOL, **GLARE_KW)
    ANCHOR_NOISE[target] = glare.stratified_ratio_check(arm_stats(f"{target}-anchor"), GROUPS[target], arm_stats(f"{target}-nominal"), tolerance_stops=CERTIFIED_TOL, **GLARE_KW)
    REPEAT_FLOORS[target] = glare.stratum_floors(NOISE[target], draws=GLARE_BOOTSTRAP_DRAWS, seed=run.PROJECT_SEED, xp=xp)
    ANCHOR_FLOORS[target] = glare.stratum_floors(ANCHOR_NOISE[target], draws=GLARE_BOOTSTRAP_DRAWS, seed=run.PROJECT_SEED, xp=xp)
    FLOORS[target] = {}
    for stratum in sorted(set(REPEAT_FLOORS[target]) | set(ANCHOR_FLOORS[target])):
        repeat_floor, anchor_floor = (REPEAT_FLOORS[target].get(stratum) or {}).get("floor"), (ANCHOR_FLOORS[target].get(stratum) or {}).get("floor")
        floor = max(value for value in (repeat_floor, anchor_floor) if value is not None)
        FLOORS[target][stratum] = {"repeat_floor": repeat_floor, "anchor_floor": anchor_floor, "floor": floor, "source": "anchor" if anchor_floor is not None and anchor_floor >= (repeat_floor or 0.0) else "repeat"}
    CLIP_SPREAD[target] = pd.concat([(subject_clipped(f"{target}-{role}") - subject_clipped(f"{target}-nominal")).abs() for role in ("repeat", "anchor")], axis=1).max(axis=1)
    stage.step(target=target, strata_measurable=NOISE[target]["strata_measurable"], anchor_measurable=ANCHOR_NOISE[target]["strata_measurable"], floors={k: round(v["floor"], 6) for k, v in FLOORS[target].items()}, sources={k: v["source"] for k, v in FLOORS[target].items()}, clip_spread_max=round(float(CLIP_SPREAD[target].max()), 6))
NOISE_RECORD = {"run_id": RUN.run_id, "attempt": ATTEMPT["attempt_id"], "rule": "per stratum, the floor is the larger of the repeat's and the anchor's floor against the nominal, each max(|median paired log2 difference|, its bootstrap standard error over views); the repeat measures run-to-run nondeterminism and the anchor the sampling noise at the run's sample count", "anchor_spp": ANCHOR_SPP, "anchor_effective_spp_min": ANCHOR_EFFECTIVE_SPP, "floors_stops": {t: FLOORS[t] for t in TARGETS}, "repeat_floor_parts": {t: REPEAT_FLOORS[t] for t in TARGETS}, "anchor_floor_parts": {t: ANCHOR_FLOORS[t] for t in TARGETS}, "certified_tolerance_stops": CERTIFIED_TOL, "certified_record": str(CERTIFIED_TOLERANCE_PATH), "clip_spread_max": {t: float(CLIP_SPREAD[t].max()) for t in TARGETS}, "repeat": {t: {k: v for k, v in NOISE[t].items() if k != "pairs"} for t in TARGETS}, "anchor": {t: {k: v for k, v in ANCHOR_NOISE[t].items() if k != "pairs"} for t in TARGETS}, "written_utc": run.utc_stamp(), "run_mode": RUN_MODE}
NOISE_PATH = RUN.write_json(RUN.dir("reports") / "noise_floor.json", NOISE_RECORD, role="report")
display(pd.DataFrame([{"target": t, "stratum": s, **v} for t in TARGETS for s, v in FLOORS[t].items()]))
stage.done("MEASURED", record=NOISE_PATH.name, jwst_measurable=NOISE["jwst"]["strata_measurable"], roman_measurable=NOISE["roman"]["strata_measurable"], anchor_effective_spp_min=ANCHOR_EFFECTIVE_SPP)

# %% [markdown]
# ## 7. Endpoint Verdicts
#
# ### 7.1 Glare, Class Luminance & Saturation
#
# Each endpoint is paired against the nominal; an endpoint whose capture the release exposure contract refused has no views to pair and fails the render check with the refusal as its reason. The glare change per stratum is compared with that stratum's floor, the larger of the repeat's and the anchor's. The family's own class luminance changes view by view against the larger of the repeat's and the anchor's change there. Each row names the view that decides its clip check, with that view's nominal and endpoint clipped fractions. A view fails the render check when the endpoint takes its subject clipped fraction above the target's clipping ceiling from at or below it in the nominal render. A view the release already renders above the ceiling is outside the exposure contract before any range applies, so its increase is reported as the clip delta rather than refused.

# %%
# score every endpoint against the nominal and the repeat floor
SAMPLER.set_phase("verdicts")
def verdict(name: str) -> dict:
    """The measured effect and render check of one endpoint arm."""
    spec = ARMS[name]
    target, item = spec["target"], spec["item"]
    if RESULTS[name].refused:
        return {"arm": name, "target": target, "family": item.family, "parameter": item.parameter, "class": item.semantic_class, "label": spec["label"], "value": spec["value"], "nominal": item.nominal,
                "glare_strata_measurable": 0, "glare_worst_stratum": None, "glare_worst_log2": None, "glare_by_stratum": "{}", "glare_detected_strata": "", "glare_within_certified": None,
                "class_views_lit": 0, "class_median_log2": None, "class_views_detected": 0, "class_median_floor": None,
                "clipped_max_arm": None, "clipped_max_nominal": None, "clip_delta_max": None, "clip_spread_repeat": float(CLIP_SPREAD[target].max()), "nominal_views_over_ceiling": None,
                "clipped_views_over": 0, "clipped_over_views": "", "clipped_over_detail": "{}", "clip_decisive_view": None, "clip_decisive_nominal": None, "clip_decisive_arm": None, "refused": True, "refusal": RESULTS[name].refusal, "render_check": "fail", "effect": "not_measured"}
    nominal, repeat = f"{target}-nominal", f"{target}-repeat"
    result = glare.stratified_ratio_check(arm_stats(name), GROUPS[target], arm_stats(nominal), tolerance_stops=CERTIFIED_TOL, **GLARE_KW)
    glare_rows = [s for s in result["strata"] if s["measurable"]]
    glare_detected = [s["stratum"] for s in glare_rows if s["stratum"] in FLOORS[target] and abs(s["median_log2_diff"]) >= DETECT_RATIO * FLOORS[target][s["stratum"]]["floor"]]
    ref, arm, rep, anc = class_means_of(nominal, item.semantic_class), class_means_of(name, item.semantic_class), class_means_of(repeat, item.semantic_class), class_means_of(f"{target}-anchor", item.semantic_class)
    joined = pd.concat([arm.rename("arm"), ref.rename("ref"), rep.rename("rep"), anc.rename("anc")], axis=1, join="inner")
    joined = joined[joined["ref"] > UNLIT_FLOOR]
    change = joined["arm"] / joined["ref"] - 1.0
    floor = pd.concat([(joined["rep"] / joined["ref"] - 1.0).abs(), (joined["anc"] / joined["ref"] - 1.0).abs()], axis=1).max(axis=1)
    detected = np.where(floor > 0.0, change.abs() >= DETECT_RATIO * floor, change.abs() > 0.0)
    clipped_ref = subject_clipped(nominal)
    clipped_arm = subject_clipped(name).reindex(clipped_ref.index)
    # a view the release already renders over the ceiling is outside the exposure contract before any range applies
    over = (clipped_ref <= CLIPPED_MAX[target]) & (clipped_arm > CLIPPED_MAX[target])
    delta = (clipped_arm - clipped_ref).dropna()
    decisive = over[over].index[0] if bool(over.any()) else (delta.idxmax() if len(delta) else None)
    return {
        "arm": name, "target": target, "family": item.family, "parameter": item.parameter, "class": item.semantic_class, "label": spec["label"], "value": spec["value"], "nominal": item.nominal,
        "glare_strata_measurable": len(glare_rows), "glare_worst_stratum": result["worst_stratum"], "glare_worst_log2": result["log2_error"],
        "glare_by_stratum": json.dumps({s["stratum"]: s["median_log2_diff"] for s in glare_rows}), "glare_detected_strata": ",".join(glare_detected), "glare_within_certified": result["within_tol"],
        "class_views_lit": int(len(joined)), "class_median_log2": float(np.median(np.log2(joined["arm"] / joined["ref"]))) if len(joined) else None,
        "class_views_detected": int(np.asarray(detected).sum()), "class_median_floor": float(floor.median()) if len(joined) else None,
        "clipped_max_arm": float(clipped_arm.max()), "clipped_max_nominal": float(clipped_ref.max()), "clip_delta_max": float((clipped_arm - clipped_ref).max()), "clip_spread_repeat": float(CLIP_SPREAD[target].max()),
        "nominal_views_over_ceiling": int((clipped_ref > CLIPPED_MAX[target]).sum()), "clipped_views_over": int(over.sum()), "clipped_over_views": ",".join(over[over].index),
        "clipped_over_detail": json.dumps({view: {"nominal": float(clipped_ref[view]), "arm": float(clipped_arm[view])} for view in over[over].index}),
        "clip_decisive_view": decisive, "clip_decisive_nominal": float(clipped_ref[decisive]) if decisive else None, "clip_decisive_arm": float(clipped_arm[decisive]) if decisive else None,
        "refused": False, "refusal": "", "render_check": "pass" if int(over.sum()) == 0 else "fail",
        "effect": "detected" if (glare_detected or int(np.asarray(detected).sum()) > 0) else "not_detected",
    }

ENDPOINTS = [name for name, arm in ARMS.items() if arm["item"] is not None]
stage = report.start("VERDICTS", endpoints=len(ENDPOINTS), detect_ratio=DETECT_RATIO)
VERDICT_ROWS = [verdict(name) for name in report.track(stage, ENDPOINTS, total=len(ENDPOINTS))]
VERDICTS = pd.DataFrame(VERDICT_ROWS)
display(VERDICTS[["arm", "value", "glare_worst_stratum", "glare_worst_log2", "glare_detected_strata", "class_median_log2", "class_views_detected", "class_views_lit", "clip_decisive_view", "clip_decisive_nominal", "clip_decisive_arm", "clip_delta_max", "nominal_views_over_ceiling", "clipped_views_over", "render_check", "effect"]])
stage.done("MEASURED", endpoints=len(VERDICTS), failed=int((VERDICTS["render_check"] == "fail").sum()), detected=int((VERDICTS["effect"] == "detected").sum()))

# %% [markdown]
# ### 7.2 Effect Figure
#
# Per endpoint, the worst glare stratum change and the median class luminance change in stops, against the repeat floors.

# %%
# plot every endpoint's glare and class effect against the repeat floor
stage = report.start("EFFECT FIGURE", endpoints=len(VERDICTS))
fig, axes = plt.subplots(1, 2, figsize=(15, max(4.0, 0.32 * len(VERDICTS) + 1.5)), sharey=True)
positions = np.arange(len(VERDICTS))
colours = [figures.ACCENT if r == "pass" else "tab:red" for r in VERDICTS["render_check"]]
axes[0].barh(positions, VERDICTS["glare_worst_log2"].fillna(0.0), color=colours)
worst_floor = {t: max((v["floor"] for v in FLOORS[t].values()), default=0.0) for t in TARGETS}
for target in TARGETS:
    axes[0].axvline(DETECT_RATIO * worst_floor[target], linestyle="--", linewidth=0.8, label=f"{target} detection {DETECT_RATIO:g}x floor")
axes[0].set_xlabel("worst-stratum glare change, stops (endpoint over nominal)")
axes[0].set_yticks(positions)
axes[0].set_yticklabels(VERDICTS["arm"], fontsize=7)
axes[0].legend(fontsize=7)
axes[0].grid(alpha=0.3, axis="x")
axes[1].barh(positions, VERDICTS["class_median_log2"].fillna(0.0), color=colours)
axes[1].set_xlabel("median own-class luminance change, stops")
axes[1].grid(alpha=0.3, axis="x")
fig.suptitle("Material range endpoints against the nominal render (red: render check failed)")
fig.tight_layout()
FIGURE_EFFECT = figures.publish(fig, RUN.dir("figures") / "endpoint_effects.png", subject="worst-stratum glare change and median own-class luminance change of every range endpoint against the nominal render", sidecar={"verdicts": VERDICTS.to_dict(orient="records"), "floors": FLOORS, "detect_ratio": DETECT_RATIO})
stage.done("MEASURED", figure=FIGURE_EFFECT.name)

# %% [markdown]
# ## 8. Midpoint Rungs
#
# ### 8.1 Rungs For Failed Endpoints
#
# A log-uniform endpoint that fails the render check is followed by a rung at the geometric midpoint between the nominal and that endpoint, rendered and scored the same way in this run. A failing table has no midpoint and is excluded.

# %%
# render and score the midpoint rung of every failed log-uniform endpoint
SAMPLER.set_phase("midpoints")
FAILED = VERDICTS[VERDICTS["render_check"] == "fail"]
RUNG_ARMS = {}
stage = report.start("RUNG LAYERS", failed=len(FAILED), midpoint_rung=MIDPOINT_RUNG)
for row in report.track(stage, list(FAILED.itertuples()), total=len(FAILED)):
    item = ARMS[row.arm]["item"]
    if MIDPOINT_RUNG and item.distribution == "log_uniform":
        midpoint = math.sqrt(float(item.nominal) * float(row.value))
        name, arm, rows = endpoint_arm(row.target, item, f"{row.label}_midpoint", midpoint)
        RUNG_ARMS[name] = arm
        LAYER_ROWS.extend({**r, "value": midpoint} for r in rows)
stage.done("MEASURED", failed_endpoints=len(FAILED), rungs=len(RUNG_ARMS))
RUNG_VERDICTS = pd.DataFrame()
if RUNG_ARMS:
    ARMS.update(RUNG_ARMS)
    RESULTS.update(capture_arms(RUNG_ARMS))
    failed_rungs = [n for n in RUNG_ARMS if not RESULTS[n].ok]
    if failed_rungs:
        raise RuntimeError(f"midpoint rung captures did not complete: {failed_rungs}")
    rows, extra_completeness, extra_drift = arm_statistics([n for n in RUNG_ARMS if not RESULTS[n].refused])
    if extra_drift:
        raise RuntimeError(f"{len(extra_drift)} rung views do not carry the published camera")
    STATS = pd.concat([STATS, pd.DataFrame(rows)], ignore_index=True)
    COMPLETENESS = pd.concat([COMPLETENESS, pd.DataFrame(extra_completeness)], ignore_index=True)
    PROBE_OFF = probe_off_liveness()
    STATS_PATH = RUN.write_text(RUN.dir("reports") / "class_statistics.csv", STATS.to_csv(index=False), role="table")
    STARTS = pd.DataFrame(START_ROWS)
    STARTS_PATH = RUN.write_text(RUN.dir("reports") / "launch_starts.csv", STARTS.to_csv(index=False), role="table")
    RUNG_VERDICTS = pd.DataFrame([verdict(n) for n in RUNG_ARMS])
    display(RUNG_VERDICTS[["arm", "value", "glare_worst_log2", "class_median_log2", "clip_decisive_view", "clip_decisive_nominal", "clip_decisive_arm", "clipped_views_over", "render_check", "effect"]])
ALL_VERDICTS = pd.concat([VERDICTS, RUNG_VERDICTS], ignore_index=True)
VERDICTS_PATH = RUN.write_text(RUN.dir("reports") / "endpoint_verdicts.csv", ALL_VERDICTS.to_csv(index=False), role="table")
LAYERS_PATH = RUN.write_text(RUN.dir("reports") / "endpoint_layers.csv", pd.DataFrame(LAYER_ROWS).to_csv(index=False), role="table")
print(f"[VERDICTS] endpoints={len(VERDICTS)} rungs={len(RUNG_VERDICTS)} table={VERDICTS_PATH}")

# %% [markdown]
# ## 9. Adopted Ranges
#
# ### 9.1 Ranges The Measurements Allow
#
# A rule bound whose endpoint passed is adopted as is. A failed log-uniform bound is replaced by its midpoint when the rung passed, and collapses to the nominal otherwise; a failed table is excluded. Each narrowing carries its reason and the evidence path, in the form the range specification accepts, so the adopted ranges resolve and validate through the same module a consumer uses.

# %%
# derive the adopted ranges, resolve them through the module and validate them
SAMPLER.set_phase("adopted")
def narrowing(target: str) -> dict[str, dict]:
    """The narrowed entries of one target's range specification, from the failed endpoints and their rungs."""
    out: dict[str, dict] = {}
    for row in ALL_VERDICTS[(ALL_VERDICTS["target"] == target) & (ALL_VERDICTS["render_check"] == "fail") & (~ALL_VERDICTS["label"].str.endswith("_midpoint"))].itertuples():
        item = ARMS[row.arm]["item"]
        entry = out.setdefault(item.family, {}).setdefault(item.parameter, {"reason": "", "evidence": f"{VERDICTS_PATH} run {RUN.run_id}"})
        cause = f"refused by the release exposure contract ({row.refusal})" if row.refused else f"clipped {row.clipped_views_over} view(s) over the ceiling"
        if item.distribution == "uniform_discrete":
            entry.setdefault("exclude", []).append(row.value)
            entry["reason"] += f"{row.value} {cause}; "
            continue
        rung = RUNG_VERDICTS[RUNG_VERDICTS["arm"] == arm_id(target, item, f"{row.label}_midpoint")] if len(RUNG_VERDICTS) else pd.DataFrame()
        adopted = float(rung.iloc[0]["value"]) if len(rung) and rung.iloc[0]["render_check"] == "pass" else float(item.nominal)
        entry[row.label] = adopted
        entry["reason"] += f"{row.label} {row.value:g} {cause}, adopted {adopted:g} ({'midpoint rung passed' if adopted != float(item.nominal) else 'midpoint rung failed or absent, collapsed to nominal'}); "
    return out

def endpoint_evidence(target: str, item, evidence: dict[str, dict]) -> dict[str, dict]:
    """The verdict rows of one parameter's rule endpoints and midpoint rungs."""
    rule_item = next(i for i in RESOLVED[target] if i.family == item.family and i.parameter == item.parameter)
    labels = [label for label, _ in rule_item.endpoints()]
    labels += [f"{label}_midpoint" for label in labels]
    return {label: evidence[arm_id(target, rule_item, label)] for label in labels if arm_id(target, rule_item, label) in evidence}

ADOPTED, ADOPTED_PATHS, ADOPTED_PROBLEMS = {}, {}, {}
stage = report.start("ADOPTED", targets=len(TARGETS))
for target in report.track(stage, TARGETS, total=len(TARGETS)):
    adopted_spec = json.loads(json.dumps(SPECS[target]))
    for family, entry in narrowing(target).items():
        adopted_spec["families"][family]["narrowed"] = entry
    ADOPTED[target] = material_ranges.resolve(adopted_spec, MATERIALS[target], TABLES_DIR)
    ADOPTED_PROBLEMS[target] = material_ranges.validate(adopted_spec, MATERIALS[target], ADOPTED[target], TABLES_DIR, stage_path=RELEASE[target], cmf=CMF, illuminant=ILLUMINANT)
    evidence = {row["arm"]: row for row in ALL_VERDICTS[ALL_VERDICTS["target"] == target].to_dict(orient="records")}
    record = {
        "schema": "material_ranges_adopted_v1", "target": target, "task_card": "G1-05", "run_id": RUN.run_id, "attempt": ATTEMPT["attempt_id"], "run_mode": RUN_MODE,
        "specification": str(SPEC_PATHS[target]), "specification_sha256": run.sha256_file(SPEC_PATHS[target]), "release_stage": str(RELEASE[target]), "release_stage_sha256": run.sha256_file(RELEASE[target]),
        "narrowed": {family: entry for family, entry in narrowing(target).items()}, "problems": ADOPTED_PROBLEMS[target],
        "parameters": [{**item.row(), "swept": bool(endpoint_evidence(target, item, evidence)), "endpoint_evidence": endpoint_evidence(target, item, evidence)} for item in ADOPTED[target]],
        "floors_stops": FLOORS[target], "certified_tolerance_stops": CERTIFIED_TOL, "detect_ratio": DETECT_RATIO, "clipped_max": CLIPPED_MAX[target],
    }
    ADOPTED_PATHS[target] = RUN.write_json(RUN.dir("reports") / f"adopted_ranges_{target}.json", record, role="report")
    stage.step(target=target, narrowed=len(record["narrowed"]), problems=len(ADOPTED_PROBLEMS[target]), record=ADOPTED_PATHS[target].name)
ADOPTED_TABLE = pd.DataFrame([item.row() for target in TARGETS for item in ADOPTED[target]])
display(ADOPTED_TABLE[["target", "family", "parameter", "nominal", "lower", "upper", "candidates", "bound_source", "fixed", "notes"]])
stage.done("MEASURED", parameters=len(ADOPTED_TABLE), narrowed=int((ADOPTED_TABLE["bound_source"] == "measured_narrowing").sum()), problems=sum(len(v) for v in ADOPTED_PROBLEMS.values()))

# %% [markdown]
# ### 9.2 Seeded Draws
#
# Episodes drawn twice from the adopted ranges under the project seed must be identical and lie inside the ranges; the draws are written for the consumer to compare against its own sampler.

# %%
# draw the seeded episodes twice, check containment and reproduction, and plot the draw distributions
stage = report.start("DRAWS", episodes=SAMPLE_EPISODES, seed=run.PROJECT_SEED)
DRAW_ROWS, DRAWS_REPRODUCE, DRAWS_CONTAINED = [], True, True
for target in report.track(stage, TARGETS, total=len(TARGETS)):
    for episode in range(SAMPLE_EPISODES):
        first, second = material_ranges.sample(ADOPTED[target], run.PROJECT_SEED, episode), material_ranges.sample(ADOPTED[target], run.PROJECT_SEED, episode)
        DRAWS_REPRODUCE &= first == second
        for item in ADOPTED[target]:
            value = first[f"{target}.{item.family}.{item.parameter}"]
            inside = value in item.candidates if item.distribution == "uniform_discrete" else item.lower <= value <= item.upper
            DRAWS_CONTAINED &= bool(inside)
            DRAW_ROWS.append({"target": target, "episode": episode, "family": item.family, "parameter": item.parameter, "value": value})
DRAWS = pd.DataFrame(DRAW_ROWS)
DRAWS_PATH = RUN.write_text(RUN.dir("reports") / "sample_draws.csv", DRAWS.to_csv(index=False), role="table")
numeric = DRAWS[pd.to_numeric(DRAWS["value"], errors="coerce").notna()].astype({"value": float})
fig, ax = plt.subplots(figsize=(13, 4.2))
labels = sorted({f"{r.target}.{r.family}.{r.parameter}" for r in numeric.itertuples()})
for index, label in enumerate(labels):
    target, family, parameter = label.split(".")
    values = numeric[(numeric["target"] == target) & (numeric["family"] == family) & (numeric["parameter"] == parameter)]["value"]
    nominal = next(float(i.nominal) for i in ADOPTED[target] if i.family == family and i.parameter == parameter)
    ax.scatter(np.full(len(values), index), np.log2(values / nominal), s=10, alpha=0.6, color=figures.ACCENT)
ax.axhline(0.0, color="grey", linewidth=0.8)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
ax.set_ylabel("log2 draw over nominal")
ax.set_title(f"{SAMPLE_EPISODES} seeded episode draws per continuous range")
fig.tight_layout()
FIGURE_DRAWS = figures.publish(fig, RUN.dir("figures") / "sample_draws.png", subject="seeded episode draws of every continuous range relative to its nominal", sidecar={"episodes": SAMPLE_EPISODES, "seed": run.PROJECT_SEED, "draws": str(DRAWS_PATH)})
stage.done("MEASURED", rows=len(DRAWS), reproduce=DRAWS_REPRODUCE, contained=DRAWS_CONTAINED, table=DRAWS_PATH.name, figure=FIGURE_DRAWS.name)

# %% [markdown]
# ## 10. Acceptance & Close-Out
#
# ### 10.1 Cost
#
# Seconds per delivered frame and peak memory per arm, read from each arm's capture reports.

# %%
# render cost per arm from the capture reports
SAMPLER.set_phase("cost")
COST = pd.DataFrame([{
    "arm": name, "views": len(res.report.get("captures", [])), "cached_launches": res.cached,
    "s_per_frame_median": float(np.median([c["timing"]["view_total_s"] for c in res.report["captures"]])) if res.report.get("captures") else float("nan"),
    "peak_process_mib": res.report["memory_peak"]["peak_process_mib"], "peak_delta_mib": res.report["memory_peak"]["peak_delta_since_start_mib"], "capture_elapsed_s": round(res.elapsed_s, 1),
} for name, res in RESULTS.items()])
display(COST)
COST_PATH = RUN.write_text(RUN.dir("reports") / "cost.csv", COST.to_csv(index=False), role="table")
print(f"[COST] arms={len(COST)} s_per_frame_median={COST['s_per_frame_median'].median():.3f} peak_process_mib_max={COST['peak_process_mib'].max():.1f} capture_elapsed_s_total={COST['capture_elapsed_s'].sum():.1f} table={COST_PATH.name}")

# %% [markdown]
# ### 10.2 Acceptance Sheet
#
# The protocol's acceptance criteria, each decided by a measurement above.

# %%
# record every acceptance criterion against its measurement
FLOORS_BEFORE = NOISE_PATH.stat().st_mtime <= VERDICTS_PATH.stat().st_mtime
FAILED_ALL = ALL_VERDICTS[(ALL_VERDICTS["render_check"] == "fail") & (~ALL_VERDICTS["label"].str.endswith("_midpoint"))]
RUNG_COVERED = all((ARMS[r.arm]["item"].distribution == "uniform_discrete") or (not MIDPOINT_RUNG) or (arm_id(r.target, ARMS[r.arm]["item"], f"{r.label}_midpoint") in RUNG_ARMS) for r in FAILED_ALL.itertuples())
ADOPTED_SOURCES = set(ADOPTED_TABLE["bound_source"])
ACCEPT.record("MR-01", "Both range specifications validate with no problem and every nominal reads back from its release", passed=not any(RANGE_PROBLEMS.values()), measured=f"parameters={len(RANGES_TABLE)} problems={sum(len(v) for v in RANGE_PROBLEMS.values())}", evidence=str(RANGES_PATH))
ACCEPT.record("MR-02", "Every endpoint override resolves through composition on its composed stage", passed=bool(len(LAYER_ROWS)) and all(r["resolved"] for r in LAYER_ROWS), measured=f"overrides={len(LAYER_ROWS)} resolved={sum(r['resolved'] for r in LAYER_ROWS)}", evidence=str(LAYERS_PATH))
ACCEPT.record("MR-03", "Every view of every arm carries its sidecar, every requested buffer and the published camera", passed=bool(len(COMPLETENESS)) and bool((COMPLETENESS["missing"] == "").all()), measured=f"views={len(COMPLETENESS)} incomplete={int((COMPLETENESS['missing'] != '').sum())} camera_drift=0", evidence=str(STATS_PATH))
ACCEPT.record("MR-04", "The repeat and the anchor measure the render noise, run-to-run nondeterminism and sampling noise, with at least one measurable JWST glare stratum, written before any endpoint comparison", passed=NOISE["jwst"]["strata_measurable"] >= 1 and ANCHOR_NOISE["jwst"]["strata_measurable"] >= 1 and FLOORS_BEFORE, measured=f"jwst_measurable={NOISE['jwst']['strata_measurable']} roman_measurable={NOISE['roman']['strata_measurable']} anchor_jwst_measurable={ANCHOR_NOISE['jwst']['strata_measurable']} floors={ {t: {k: round(v['floor'], 6) for k, v in FLOORS[t].items()} for t in TARGETS} } sources={ {t: {k: v['source'] for k, v in FLOORS[t].items()} for t in TARGETS} } written_before_verdicts={FLOORS_BEFORE}", evidence=str(NOISE_PATH))
ACCEPT.record("MR-05", "Every endpoint carries a verdict and every failing log-uniform endpoint carries its midpoint rung", passed=len(VERDICTS) == len(ENDPOINTS) and RUNG_COVERED, measured=f"endpoints={len(VERDICTS)} failed={len(FAILED_ALL)} refused={int(VERDICTS['refused'].sum())} probe_off_launches={len(PROBE_OFF)} rungs={len(RUNG_ARMS)} detected={int((VERDICTS['effect'] == 'detected').sum())}", evidence=str(VERDICTS_PATH))
ACCEPT.record("MR-06", "The adopted ranges validate with no problem and every bound is the rule bound or a measured narrowing", passed=not any(ADOPTED_PROBLEMS.values()) and ADOPTED_SOURCES <= {"rule", "measured_narrowing"}, measured=f"problems={sum(len(v) for v in ADOPTED_PROBLEMS.values())} bound_sources={sorted(ADOPTED_SOURCES)}", evidence=",".join(str(p) for p in ADOPTED_PATHS.values()))
ACCEPT.record("MR-07", "Seeded draws from the adopted ranges reproduce and lie inside them", passed=DRAWS_REPRODUCE and DRAWS_CONTAINED, measured=f"episodes={SAMPLE_EPISODES} per target reproduce={DRAWS_REPRODUCE} contained={DRAWS_CONTAINED}", evidence=str(DRAWS_PATH))
FINAL_STARTS = STARTS.drop_duplicates("launch", keep="last") if len(STARTS) else STARTS
ACCEPT.record("MR-08", "Every measured launch started normally, its shader warm-up and stage load each within the ceiling", passed=bool(len(FINAL_STARTS)) and bool(FINAL_STARTS["normal_start"].all()), measured=f"launches={len(FINAL_STARTS)} abnormal={int((~FINAL_STARTS['normal_start']).sum()) if len(FINAL_STARTS) else 0} relaunched={int(FINAL_STARTS['relaunched'].sum()) if len(FINAL_STARTS) else 0} shader_warmup_max_s={FINAL_STARTS['shader_warmup_s'].max() if len(FINAL_STARTS) else None} stage_load_max_s={FINAL_STARTS['stage_load_s'].max() if len(FINAL_STARTS) else None} ceiling_s={MAX_WARMUP_S}", evidence=str(STARTS_PATH))
ACCEPT.record("MR-09", "The anchor accumulates its declared sample count on every view, read back from the renderer", passed=ANCHOR_EFFECTIVE_SPP >= ANCHOR_SPP, measured=f"anchor_spp={ANCHOR_SPP} effective_spp_min={ANCHOR_EFFECTIVE_SPP} views={len(ANCHOR_ACCUMULATION)}", evidence=str(ANCHOR_ACCUMULATION_PATH))
display(ACCEPT.frame())
ACCEPT_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} sheet={ACCEPT_PATH}")

# %% [markdown]
# ### 10.3 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this run", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 10.4 Close-Out
#
# The headline numbers and the artifact paths a restart or a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"],
    "arms": len(ARMS), "endpoints": len(VERDICTS), "rungs": len(RUNG_ARMS), "frames": int(sum(len(a["views"]) for a in ARMS.values())),
    "render_check_failed": int((VERDICTS["render_check"] == "fail").sum()), "effect_detected": int((VERDICTS["effect"] == "detected").sum()),
    "narrowed_parameters": int((ADOPTED_TABLE["bound_source"] == "measured_narrowing").sum()), "anchor_spp": ANCHOR_SPP, "anchor_effective_spp_min": ANCHOR_EFFECTIVE_SPP, "probe_off_launches": len(PROBE_OFF), "floors_stops": {t: {k: v["floor"] for k, v in FLOORS[t].items()} for t in TARGETS}, "certified_tolerance_stops": CERTIFIED_TOL,
    "adopted": {t: str(p) for t, p in ADOPTED_PATHS.items()}, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts,
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent", "capture_workers": CAPTURE_WORKERS, "peak_gpu_mib_sampled": round(SAMPLER.peak_gpu_mib(), 1), "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE artifacts] ranges={RANGES_PATH} layers={LAYERS_PATH} stats={STATS_PATH} noise={NOISE_PATH} verdicts={VERDICTS_PATH} adopted={','.join(str(p) for p in ADOPTED_PATHS.values())} draws={DRAWS_PATH} cost={COST_PATH} cache={WORKSPACE / 'cache'}")
print(f"[{EXPERIMENT} done] green={ACCEPT.green} endpoints={len(VERDICTS)} failed={SUMMARY['render_check_failed']} detected={SUMMARY['effect_detected']} narrowed={SUMMARY['narrowed_parameters']} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
