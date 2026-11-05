# %% [markdown]
# # Reconstruction Comparison V1
#
# Reuse and reproduction study, stage `reconstruction_comparison_v1`. The corrected telescope releases exist because the first rebuilds carried reconstruction artifacts that an inspector would learn as healthy appearance. This stage puts the delivered NASA model, the first rebuild and the corrected rebuild of one telescope side by side in one Isaac Sim stage, renders all three through the release's own cameras under one calibrated exposure, measures what each rebuild changed against a repeat-render noise floor, renders the corrected release's reconstruction stage by stage from the chain that built it, audits both rebuilds, and compares the corrected components with the reference photographs as evidence.
#
# The target comes from `DT_TARGET`, the subjects from this experiment's `COMPARE_<TARGET>_*` knobs, and the chain from `COMPARE_CHAIN_ATTEMPT`. Protocol `research/studies/reuse_reproduction/protocols/reconstruction_comparison_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Subjects & The Side-By-Side Stage](#3-subjects--the-side-by-side-stage)
# - [4. Renders Under One Exposure](#4-renders-under-one-exposure)
# - [5. What Each Rebuild Changed](#5-what-each-rebuild-changed)
# - [6. The Reconstruction Stage By Stage](#6-the-reconstruction-stage-by-stage)
# - [7. Appearance Audit Before & After](#7-appearance-audit-before--after)
# - [8. Photo Consistency](#8-photo-consistency)
# - [9. Report & Close-Out](#9-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness every stage starts from.

# %%
# imports
import colorsys  # hue swatches in the photo figure
import json  # records, labels and sidecars
import os  # environment knobs and attempt binding
import platform  # runtime identity
import sys  # interpreter identity
import time  # wall-clock for the stage and each phase
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # every figure
import numpy as np  # buffers, masks and hue statistics
import pandas as pd  # evidence tables
import yaml  # the subtree specification's exclusions
from IPython.display import display  # dataframe display
from matplotlib.colors import rgb_to_hsv  # vectorised hue and saturation of photo and render pixels
from PIL import Image  # reference photographs
from pxr import Gf, Sdf, Usd, UsdGeom  # subject wrappers, frame rotation and bounds

import dtlib  # package root for the checkout location
from dtlib import allocation, appearance_audit, appearance_spec, config, figures, perf, renderstage, report, run, telemetry  # harness
from programs import side_by_side  # the side-by-side stage author

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "reconstruction_comparison_v1"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")
Image.MAX_IMAGE_PIXELS = None

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, target=TARGET, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The renders run as container steps inside this job's shard grant; the grant is read, not assumed.

# %%
# read the granted allocation
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards_granted": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "devices": len(GRANTED.device_uuids), "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, devices=len(GRANTED.device_uuids))

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The stage binds to the attempt `tools/allocate_attempt.py` allocated for it and seeds every library that takes a seed.

# %%
# bind this run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler for the whole stage
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid or 'host only'} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable, resolved from the common layer, the appearance audit's layer (so both rebuilds are audited under its exact rules), the target layer and this experiment's layer, then frozen.

# %%
# resolve and freeze the configuration
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / "appearance_audit_v1.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUN_MODE = K.run_mode
PACKAGE_PATH = config.path_resolver(TEAM_ROOT)
PREFIX = f"COMPARE_{TARGET.upper()}"
SUBJECT_KNOBS = {role: (K(f"{PREFIX}_{role.upper()}_STAGE", ""), K(f"{PREFIX}_{role.upper()}_LABEL", role)) for role in ("nasa", "first", "corrected")}
DELIVERED_FRAME = tuple(K(f"{PREFIX}_DELIVERED_FRAME_XYZ_DEG", "0,0,0", config.as_float_list, units="deg", note="rotateXYZ turning the delivered model, after its up-axis conversion, into the frame the rebuilds compose"))
FRAME_EXTENT_TOLERANCE = K("COMPARE_FRAME_EXTENT_TOLERANCE", 0.02, float, units="fraction", note="largest per-axis relative extent difference between the delivered subject and the first rebuild, which carries the delivered geometry, for the two to share one frame")
CHAIN_ATTEMPT = K("COMPARE_CHAIN_ATTEMPT", "", note="target_build_v1 attempt whose stages and release package the comparison renders")
PRESET_KNOB = K("COMPARE_PRESET", "")
VIEW_NAMES = K("COMPARE_VIEWS", "", config.as_str_list, test=K("COMPARE_VIEWS_TEST", "three_quarter_upper", config.as_str_list))
PROCESS_VIEW = K("COMPARE_PROCESS_VIEW", "three_quarter_upper")
WIDTH = K("COMPARE_WIDTH", 1920, int, units="px", test=K("COMPARE_WIDTH_TEST", 640, int, units="px"))
HEIGHT = K("COMPARE_HEIGHT", 1080, int, units="px", test=K("COMPARE_HEIGHT_TEST", 360, int, units="px"))
TOTAL_SPP = K("COMPARE_TOTAL_SPP", 128, int, units="samples", test=K("COMPARE_TOTAL_SPP_TEST", 16, int, units="samples"))
RENDER_WORKERS = K("COMPARE_RENDER_WORKERS", 4, int, units="owners")
RENDER_REQUIRED_MIB = K("COMPARE_RENDER_REQUIRED_MIB", 8104, int, units="MiB")
RENDER_TIMEOUT_S = K("COMPARE_RENDER_TIMEOUT_S", 3600.0, float, units="s")
MIN_CLASSES = K("COMPARE_MIN_CLASSES", 2, int, units="classes", note="labelled classes every view of a labelled subject must show; the release and chain subjects are framed by the rig built for them")
FIRST_MIN_CLASSES = K("COMPARE_FIRST_MIN_CLASSES", 1, int, units="classes", note="the first rebuild predates the geometry the rig frames, so a close-up one of its larger parts fills is a real frame; one labelled class still refuses an unlabelled one")
MAX_UNLABELLED_FRACTION = K("COMPARE_MAX_UNLABELLED_FRACTION", 0.01, float, units="fraction", note="unlabelled pixels a labelled subject may show")
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
EXPOSURE_LADDER = K("EXPOSURE_LADDER", "2.0,2e-9,1", test=K("EXPOSURE_LADDER_TEST", "2.0,2e-9,4"))
EXPOSURE_LADDER_SPP = K("EXPOSURE_LADDER_SPP", 32, int, units="samples")
EXPOSURE_BAND_LOW = K("EXPOSURE_BAND_LOW", 0.05, float, units="fraction")
EXPOSURE_BAND_HIGH = K("EXPOSURE_BAND_HIGH", 0.90, float, units="fraction")
EXPOSURE_TARGET_MEDIAN = K("EXPOSURE_TARGET_MEDIAN", 0.2121, float, units="fraction")
EXPOSURE_CLIPPED_MAX = K("EXPOSURE_CLIPPED_MAX", 0.25, float, units="fraction")
EXPOSURE_SUBJECT_MIN_FRACTION = K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float, units="fraction")
EXPOSURE_DEPTH_BACKGROUND_FACTOR = K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float)
EXPOSURE_PROBE_STOPS = K("EXPOSURE_PROBE_STOPS", 2.0, float, units="stops")
EXPOSURE_SETTLE_STEPS = K("EXPOSURE_SETTLE_STEPS", 1, int, units="steps")
GAP_M = K("COMPARE_GAP_M", 10.0, float, units="m")
NOISE_PERCENTILE = K("COMPARE_NOISE_PERCENTILE", 95.0, float, units="percentile")
PHOTO_SATURATION_MIN = K("PHOTO_SATURATION_MIN", 0.15, float, units="fraction")
PHOTO_VALUE_MIN = K("PHOTO_VALUE_MIN", 0.15, float, units="fraction")
PHOTO_HUE_CLUSTERS = K("PHOTO_HUE_CLUSTERS", 4, int, units="clusters")
PHOTO_HUE_TOLERANCE_DEG = K("PHOTO_HUE_TOLERANCE_DEG", 25.0, float, units="deg")
PHOTO_MIN_PIXELS = K("PHOTO_MIN_PIXELS", 400, int, units="px")
PHOTO_MAX_EDGE_PX = K("PHOTO_MAX_EDGE_PX", 512, int, units="px", note="photographs are reduced to this longest edge before hue clustering")
PHOTO_KMEANS_ITERATIONS = K("PHOTO_KMEANS_ITERATIONS", 50, int, units="iterations")
PHOTO_RENDER_SAMPLE_PX = K("PHOTO_RENDER_SAMPLE_PX", 20000, int, units="px", note="class pixels sampled for the rendered hue, seeded")
DELTA_SCALE = K("COMPARE_DELTA_SCALE", 10.0, float, units="noise floors", note="the delta columns saturate at this multiple of the view's noise floor")
LIGHTING_VARIANT_PRIM = K("LIGHTING_VARIANT_PRIM", "/World/Environment")
LIGHTING_VARIANT_SET = K("LIGHTING_VARIANT_SET", "lighting")
SPEC_PATH = K("APPEARANCE_SPEC", f"config/targets/{TARGET}/appearance_spec.yaml", PACKAGE_PATH)
SUBTREE_SPEC = K("SUBTREE_SPEC", f"config/targets/{TARGET}/subtree_spec.yaml", PACKAGE_PATH)
OPTICAL_CLASSES = set(K("APPEARANCE_OPTICAL_CLASSES", "", config.as_str_list))
FACETING_CLASSES = set(K("APPEARANCE_FACETING_CLASSES", "", config.as_str_list))
COATED_FAMILIES = set(K("AUDIT_COATED_FAMILIES", "", config.as_str_list))
SHADING_NETWORK = K("SHADING_NETWORK_JSON", "", config.as_path)
LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")
MEASURED_ROOT = K("MEASURED_ROOT", "/World/Looks/MeasuredMaterials")
THRESHOLDS = appearance_audit.Thresholds(
    grayscale_spread_max=K("AUDIT_GRAYSCALE_SPREAD_MAX", 0.02, float, units="fraction"),
    below_surface_fraction_max=K("AUDIT_BELOW_SURFACE_MAX", 0.01, float, units="fraction"),
    uv_abs_max=K("AUDIT_UV_ABS_MAX", 100.0, float, units="texture units"),
    coincident_tolerance_m=K("AUDIT_COINCIDENT_TOLERANCE_M", 0.001, float, units="m"),
    footprint_iou_min=K("AUDIT_FOOTPRINT_IOU_MIN", 0.8, float, units="fraction"),
    tint_hue_low_deg=K("AUDIT_TINT_HUE_LOW_DEG", 250.0, float, units="deg"),
    tint_hue_high_deg=K("AUDIT_TINT_HUE_HIGH_DEG", 355.0, float, units="deg"),
    tint_saturation_min=K("AUDIT_TINT_SATURATION_MIN", 0.05, float, units="fraction"),
    faceted_fraction_max=K("AUDIT_FACETED_FRACTION_MAX", 0.1, float, units="fraction"),
    faceted_angle_deg=K("AUDIT_FACETED_ANGLE_DEG", 1.0, float, units="deg"),
    faceted_crease_deg=K("AUDIT_FACETED_CREASE_DEG", 30.0, float, units="deg"),
)
FIGURE_DPI = K("AUDIT_FIGURE_DPI", 140, int, units="dpi")
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} target={TARGET} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} chain={CHAIN_ATTEMPT or 'absent'} px={WIDTH}x{HEIGHT} spp={TOTAL_SPP} workers={RENDER_WORKERS}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory tree under the attempt; every render, table and figure below lands in it.

# %%
# open the run
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, resolved_config_yaml=K.to_yaml())
FIGURES: dict[str, str] = {}
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')}")

# %% [markdown]
# ## 3. Subjects & The Side-By-Side Stage
#
# ### 3.1 The Chain Attempt
#
# The corrected release and its reconstruction stages come from one chain attempt; each product is taken from that stage's newest green full run.

# %%
# resolve the chain attempt's stage products
SAMPLER.set_phase("subjects")
stage = report.start("CHAIN", attempt=CHAIN_ATTEMPT or "absent")
if not CHAIN_ATTEMPT:
    raise ValueError("COMPARE_CHAIN_ATTEMPT names no chain attempt; the corrected release and the reconstruction stages come from one")
CHAIN_RUNS = Path(CHAIN_ATTEMPT) / "outputs" / "runs"
CHAIN_PRODUCTS = {
    "raw_aligned": ("geometry_rebuild_v1", "geometry/raw_aligned.usda"),
    "geometry_candidate": ("geometry_rebuild_v1", "usd/rebuilt_candidate.usda"),
    "measured_scene": ("measured_materials_v1", "usd/scene_v1_working.usda"),
}
CHAIN: dict[str, Path] = {}
for product, (producer, relative) in CHAIN_PRODUCTS.items():
    CHAIN[product] = run.Run.latest(CHAIN_RUNS, producer, relative, modes=("full",), require_green=True)
    stage.step(product=product, producer=producer, path=CHAIN[product])
GATE_RUN = run.Run.latest(CHAIN_RUNS, "release_gate_v1", "package", modes=("full",), require_green=True).parent
packages = sorted((GATE_RUN / "package").glob("*/*.usda"))
if len(packages) != 1:
    raise RuntimeError(f"release gate run {GATE_RUN.name} holds {len(packages)} package roots, expected one")
CHAIN["release_package"] = packages[0]
display(pd.DataFrame([{"product": k, "path": str(v)} for k, v in CHAIN.items()]))
stage.done("MEASURED", products=len(CHAIN), gate_run=GATE_RUN.name, package=CHAIN["release_package"].name)

# %% [markdown]
# ### 3.2 The Three Subjects
#
# Each subject is identified by its root digest and the digest of every layer it composes, and measured in Z-up metres whatever frame it declares. The delivered model is turned by the target's delivered-frame rotation into the frame the rebuilds compose, so every column shows the same side of the telescope.

# %%
# resolve and digest the three subjects
stage = report.start("SUBJECTS", target=TARGET)
defaults = {"nasa": CHAIN["raw_aligned"], "corrected": CHAIN["release_package"]}
SUBJECTS: dict[str, dict] = {}
for role, (path_text, label) in SUBJECT_KNOBS.items():
    path = Path(path_text) if path_text else defaults.get(role)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"subject {role} resolves to {path}, which is absent")
    SUBJECTS[role] = {"role": role, "label": label, "path": path, **side_by_side.measure(path, DELIVERED_FRAME if role == "nasa" else (0.0, 0.0, 0.0))}
    stage.step(role=role, label=label, sha256=SUBJECTS[role]["sha256"][:16], closure=SUBJECTS[role]["closure_sha256"][:16], frame_xyz_deg=SUBJECTS[role]["frame_xyz_deg"], extent_m=[round(v, 2) for v in SUBJECTS[role]["extent_m"]])
SUBJECT_TABLE = pd.DataFrame([{k: v for k, v in s.items() if k in ("role", "label", "path", "up_axis", "meters_per_unit", "frame_xyz_deg", "extent_m", "sha256", "closure_sha256", "closure_layers")} for s in SUBJECTS.values()])
display(SUBJECT_TABLE)
SUBJECT_TABLE.to_csv(RUN.dir("reports") / "subjects.csv", index=False)
RUN.register(RUN.dir("reports") / "subjects.csv", role="report")
stage.done("MEASURED", subjects=len(SUBJECTS), delivered_frame_xyz_deg=list(DELIVERED_FRAME))

# %% [markdown]
# ### 3.3 The Presets Every Subject Renders Under
#
# The corrected release's lighting presets and calibrated exposure light all three subjects, so a difference between columns is the subject, not the lighting. The release's own recorded cameras frame them.

# %%
# read the corrected release's presets, calibration and recorded views
stage = report.start("PRESETS", package=CHAIN["release_package"].name)
PACKAGE_DIR = CHAIN["release_package"].parent
PRESETS_LAYER = PACKAGE_DIR / "layers" / "lighting_presets_v1.usda"
EXPOSURE = json.loads((PACKAGE_DIR / "lighting_exposure_v1.json").read_text(encoding="utf-8"))
PRESET = PRESET_KNOB or sorted(EXPOSURE["presets"])[0]
CALIBRATION = EXPOSURE["presets"][PRESET]
recorded = json.loads((PACKAGE_DIR / "validation_renders" / PRESET / "views.json").read_text(encoding="utf-8"))
VIEWS = [dict(view, tag=PRESET, variant={"set": LIGHTING_VARIANT_SET, "selection": PRESET}) for view in recorded if not VIEW_NAMES or view["name"] in VIEW_NAMES]
if PROCESS_VIEW not in {v["name"] for v in recorded}:
    raise ValueError(f"process view {PROCESS_VIEW} is not one of the release's recorded views {[v['name'] for v in recorded]}")
PROCESS_VIEWS = [dict(view, tag=PRESET, variant={"set": LIGHTING_VARIANT_SET, "selection": PRESET}) for view in recorded if view["name"] == PROCESS_VIEW]
RENDER_KNOBS = {**K.values(), "EXPOSURE_TONEMAP_OP": CALIBRATION["tonemap_op"], "EXPOSURE_FILM_ISO": CALIBRATION["film_iso"], "EXPOSURE_F_NUMBER": CALIBRATION["f_number"], "EXPOSURE_RESPONSIVITY": CALIBRATION["responsivity"], "EXPOSURE_SRGB_TO_GAMMA": CALIBRATION["srgb_to_gamma"]}
display(pd.DataFrame([{"preset": PRESET, "exposure_time_s": CALIBRATION["exposure_time_s"], "calibration_view": CALIBRATION["calibration_view"], "views": len(VIEWS), "process_view": PROCESS_VIEW, "presets_layer": str(PRESETS_LAYER)}]).T.rename(columns={0: "value"}))
stage.done("MEASURED", preset=PRESET, views=len(VIEWS), exposure_time_s=CALIBRATION["exposure_time_s"])

# %% [markdown]
# ### 3.4 The Side-By-Side Stage
#
# One Isaac Sim stage holds all three subjects left to right in Z-up metres, each labelled and framed by its own camera with an overview camera over the set, lit by the corrected release's presets.

# %%
# author the side-by-side stage and read its sidecar
stage = report.start("SIDE BY SIDE", subjects=len(SUBJECTS), gap_m=GAP_M)
SIDE_STAGE = RUN.dir("usd") / f"{TARGET}_side_by_side_v2.usda"
names = {"nasa": "NasaDelivered", "first": "FirstRebuild", "corrected": "CorrectedRebuild"}
side_args = [arg for role, subject in SUBJECTS.items() for arg in ("--subject", f"{names[role]}:{subject['label']}={subject['path']}")]
side_args += ["--frame", f"{names['nasa']}={','.join(str(v) for v in DELIVERED_FRAME)}"] if any(DELIVERED_FRAME) else []
side_code = side_by_side.main([*side_args, "--out", str(SIDE_STAGE), "--environment", str(PRESETS_LAYER), "--gap-m", str(GAP_M)])
SIDE = json.loads(SIDE_STAGE.with_suffix(".sidecar.json").read_text(encoding="utf-8"))
RUN.register(SIDE_STAGE, role="usd")
RUN.register(SIDE_STAGE.with_suffix(".sidecar.json"), role="report")
display(pd.DataFrame([{k: s[k] for k in ("scope", "label", "y_offset_m", "extent_m", "closure_layers")} for s in SIDE["subjects"]]))
stage.done("AUTHORED" if side_code == 0 else "FAILED", stage_path=SIDE_STAGE.name, prims=SIDE["composed_prims"], anonymous=len(SIDE["anonymous_layers"]), span_m=round(SIDE["span_m"], 2))

# %% [markdown]
# ## 4. Renders Under One Exposure
#
# ### 4.1 Render Wrappers
#
# Each subject renders standalone through a wrapper layer that sublayers the corrected presets above it. The delivered model's own camera, lights and default cube, the export artifacts the rebuild excludes, are switched off in its wrapper so it is lit exactly as the rebuilds are, and its children under `/World` carry the delivered-frame rotation, since the capture camera is authored under `/World`. The delivered wrapper's composed extents are checked against the first rebuild's, which keeps the delivered geometry, so the frame check reads what the renders see.

# %%
# author one wrapper per subject and per reconstruction stage
SAMPLER.set_phase("renders")
stage = report.start("WRAPPERS", subjects=len(SUBJECTS), process=len(CHAIN))
EXCLUDED = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8")).get("exclude_source_paths", [])]


def turn_children(wrapped: Usd.Stage, subject: Path, frame: tuple[float, float, float]) -> list[str]:
    """Prepend the frame rotation to every child of the subject's /World, since the capture camera is authored under /World and would turn with it."""
    source = Usd.Stage.Open(str(subject))
    if UsdGeom.GetStageUpAxis(source) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(source) != 1.0:
        raise ValueError(f"{subject} is not Z-up metres; the wrapper would turn it by {frame} without the conversion the side-by-side stage applies")
    root = source.GetDefaultPrim()
    if not root or root.GetPath() != Sdf.Path("/World"):
        raise ValueError(f"{subject} has no /World default prim whose children the frame rotation {frame} can turn")
    turned = []
    for child in root.GetChildren():
        xf = UsdGeom.Xformable(wrapped.GetPrimAtPath(child.GetPath()))
        if not xf:
            if any(p.IsA(UsdGeom.Gprim) for p in Usd.PrimRange(child)):
                raise ValueError(f"{child.GetPath()} in {subject} holds geometry but cannot carry the frame rotation")
            continue
        order = list(xf.GetXformOpOrderAttr().Get() or [])
        xf.AddRotateXYZOp(opSuffix="frame").Set(Gf.Vec3f(*frame))
        xf.GetXformOpOrderAttr().Set(["xformOp:rotateXYZ:frame", *order])
        turned.append(child.GetPath().pathString)
    return turned


def wrapper(name: str, subject: Path, *, deactivate: list[str], frame: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Path:
    """A root layer with the presets above the subject, the named export artifacts switched off and the subject turned by the given frame rotation."""
    path = RUN.dir("usd") / f"wrap_{name}.usda"
    layer = Sdf.Layer.CreateNew(str(path)) if not path.exists() else Sdf.Layer.FindOrOpen(str(path))
    layer.Clear()
    layer.subLayerPaths = [str(PRESETS_LAYER), str(subject)]
    wrapped = Usd.Stage.Open(layer)
    if any(frame):
        turned = turn_children(wrapped, subject, frame)
        print(f"[FRAME] wrapper={path.name} frame_xyz_deg={list(frame)} turned={turned}", flush=True)
    UsdGeom.SetStageUpAxis(wrapped, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(wrapped, 1.0)
    for artifact in deactivate:
        if wrapped.GetPrimAtPath(artifact):
            wrapped.OverridePrim(artifact).SetActive(False)
    layer.defaultPrim = "World"
    layer.Save()
    return path


WRAPPED = {role: wrapper(role, subject["path"], deactivate=EXCLUDED if role == "nasa" else [], frame=DELIVERED_FRAME if role == "nasa" else (0.0, 0.0, 0.0)) for role, subject in SUBJECTS.items()}
WRAPPED_PROCESS = {product: wrapper(f"process_{product}", path, deactivate=EXCLUDED if product == "raw_aligned" else [], frame=DELIVERED_FRAME if product == "raw_aligned" else (0.0, 0.0, 0.0)) for product, path in CHAIN.items()}
for name, path in {**WRAPPED, **WRAPPED_PROCESS}.items():
    stage.step(wrapper=name, path=path.name)
# the first rebuild keeps the delivered geometry, so matching per-axis extents of the two wrappers the renders open show the delivered subject in the rebuilds' frame
def rendered_extent(role: str) -> list[float]:
    """Per-axis extent of one subject as its render wrapper composes it, export artifacts off and frame applied."""
    composed = Usd.Stage.Open(str(WRAPPED[role]))
    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(composed.GetPrimAtPath(SUBJECTS[role]["default_prim"])).ComputeAlignedRange()
    return [float(v) for v in bound.GetSize()]


RENDERED_EXTENT = {role: rendered_extent(role) for role in ("nasa", "first")}
FRAME_DEVIATION = max(abs(d - f) / f for d, f in zip(RENDERED_EXTENT["nasa"], RENDERED_EXTENT["first"], strict=True))
FRAME_SHARED = bool(FRAME_DEVIATION <= FRAME_EXTENT_TOLERANCE)
print(f"[FRAME] delivered_extent_m={[round(v, 4) for v in RENDERED_EXTENT['nasa']]} first_extent_m={[round(v, 4) for v in RENDERED_EXTENT['first']]} frame_xyz_deg={list(DELIVERED_FRAME)} deviation={FRAME_DEVIATION:.4f} tolerance={FRAME_EXTENT_TOLERANCE} shared={FRAME_SHARED}", flush=True)
stage.done("AUTHORED", wrappers=len(WRAPPED) + len(WRAPPED_PROCESS), excluded=len(EXCLUDED), frame_deviation=round(FRAME_DEVIATION, 4), frame_shared=FRAME_SHARED)

# %% [markdown]
# ### 4.2 The Capture Wave
#
# Every subject renders every requested view, the corrected subject renders a second time as a fresh launch for the noise floor, and every reconstruction stage renders the process view. The launches are independent, so they run at the measured owner count inside the grant.

# %%
# render the subjects, the noise repeat and the reconstruction stages as one parallel wave
stage = report.start("CAPTURES", workers=RENDER_WORKERS, required_mib=RENDER_REQUIRED_MIB * RENDER_WORKERS, px=f"{WIDTH}x{HEIGHT}", spp=TOTAL_SPP)
allocation.require(GRANTED, RENDER_REQUIRED_MIB * RENDER_WORKERS, what=f"{RENDER_WORKERS} capture owners")


def request(name: str, stage_path: Path, views: list[dict], labelled: bool, min_classes: int = MIN_CLASSES) -> dict:
    """One capture launch at the release frame, sample count and calibrated exposure, never served from a cache."""
    return {
        "name": f"compare_{name}", "stage_path": stage_path, "views": views, "out_dir": RUN.dir("renders") / name, "log_path": RUN.dir("logs") / f"capture_{name}.log",
        "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": RENDER_KNOBS, "exposure_mode": "fixed", "exposure_time_s": float(CALIBRATION["exposure_time_s"]),
        "calibration_view": CALIBRATION["calibration_view"] if any(v["name"] == CALIBRATION["calibration_view"] for v in views) else None,
        "require_semantic_classes": min_classes if labelled else 0, "max_unlabelled_fraction": MAX_UNLABELLED_FRACTION if labelled else 1.0, "timeout_s": RENDER_TIMEOUT_S, "cache": None, "extra_flags": ["--variant-prim", LIGHTING_VARIANT_PRIM],
    }


REQUESTS = {role: request(role, path, VIEWS, role != "nasa", FIRST_MIN_CLASSES if role == "first" else MIN_CLASSES) for role, path in WRAPPED.items()}
REQUESTS["corrected_repeat"] = request("corrected_repeat", WRAPPED["corrected"], VIEWS, True)
REQUESTS.update({f"process_{product}": request(f"process_{product}", path, PROCESS_VIEWS, product != "raw_aligned") for product, path in WRAPPED_PROCESS.items()})
CAPTURES = renderstage.capture_many(REQUESTS, workers=RENDER_WORKERS)
for name, result in CAPTURES.items():
    stage.step(request=name, status=result.status, views=result.report.get("views", 0), elapsed_s=round(result.elapsed_s, 1))
CAPTURE_TABLE = pd.DataFrame([{"request": name, "status": r.status, "views": r.report.get("views", 0), "elapsed_s": round(r.elapsed_s, 1), "peak_mib": (r.report.get("memory_peak") or {}).get("peak_process_mib"), "reason": r.reason} for name, r in CAPTURES.items()])
display(CAPTURE_TABLE)
CAPTURES_OK = bool((CAPTURE_TABLE["status"] == "MEASURED").all())
stage.done("RENDERED" if CAPTURES_OK else "FAILED", requests=len(CAPTURES), measured=int((CAPTURE_TABLE["status"] == "MEASURED").sum()))

# %% [markdown]
# ## 5. What Each Rebuild Changed
#
# ### 5.1 Buffers & The Noise Floor
#
# Luma comes from each render's RGB buffer, class masks from the corrected rebuild's semantic buffer and label map. The noise floor is the chosen percentile of the luma difference between the corrected subject and its repeat, over the subject's pixels.

# %%
# load the buffers and measure the per-view noise floor
SAMPLER.set_phase("deltas")
stage = report.start("NOISE FLOOR", views=len(VIEWS), percentile=NOISE_PERCENTILE)


def luma(role: str, view: str) -> np.ndarray:
    """Rec. 709 luma of a render in [0, 1]."""
    rgb = np.load(RUN.dir("renders") / role / f"{view}__rgb.npy")[..., :3].astype(np.float64) / 255.0
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def class_masks(role: str, view: str) -> dict[str, np.ndarray]:
    """Boolean mask per semantic class of one render, from its buffer and label map."""
    ids = np.load(RUN.dir("renders") / role / f"{view}__semantic_segmentation.npy")
    labels = json.loads((RUN.dir("renders") / role / f"{view}.labels.json").read_text(encoding="utf-8"))
    table = labels["annotators"]["semantic_segmentation"]["idToLabels"]
    return {entry["class"]: ids == int(key) for key, entry in table.items() if entry.get("class") not in ("BACKGROUND", "UNLABELLED")}


NOISE = {}
for view in VIEWS:
    masks = class_masks("corrected", view["name"])
    subject = np.any(np.stack(list(masks.values())), axis=0) if masks else np.ones_like(luma("corrected", view["name"]), dtype=bool)
    NOISE[view["name"]] = float(np.percentile(np.abs(luma("corrected", view["name"]) - luma("corrected_repeat", view["name"]))[subject], NOISE_PERCENTILE))
    stage.step(view=view["name"], noise_floor=round(NOISE[view["name"]], 5), subject_px=int(subject.sum()))
display(pd.DataFrame([{"view": k, "noise_floor": v} for k, v in NOISE.items()]))
stage.done("MEASURED", views=len(NOISE), median_floor=round(float(np.median(list(NOISE.values()))), 5))

# %% [markdown]
# ### 5.2 Three Subjects Per View
#
# Each view shows the delivered model, the first rebuild and the corrected rebuild under one exposure, then the luma change the first rebuild made to the delivered model and the change the correction made to the first rebuild, both scaled to a multiple of the view's noise floor.

# %%
# publish one comparison figure per view with its two delta columns
stage = report.start("COMPARISON FIGURES", views=len(VIEWS), delta_scale=DELTA_SCALE)
for view in VIEWS:
    name = view["name"]
    images = [np.load(RUN.dir("renders") / role / f"{name}__rgb.npy")[..., :3] for role in ("nasa", "first", "corrected")]
    first_delta = np.abs(luma("first", name) - luma("nasa", name))
    fix_delta = np.abs(luma("corrected", name) - luma("first", name))
    fig, axes = plt.subplots(1, 5, figsize=(26, 4.4))
    for axis, image, role in zip(axes[:3], images, ("nasa", "first", "corrected"), strict=True):
        axis.imshow(image)
        axis.set_title(SUBJECTS[role]["label"])
    for axis, delta, title in ((axes[3], first_delta, "first rebuild minus delivered"), (axes[4], fix_delta, "corrected minus first rebuild")):
        shown = axis.imshow(delta, cmap="magma", vmin=0.0, vmax=DELTA_SCALE * max(NOISE[name], 1e-4))
        axis.set_title(f"|luma change|, {title}")
        fig.colorbar(shown, ax=axis, fraction=0.03)
    for axis in axes:
        axis.set_axis_off()
    fig.suptitle(f"{TARGET} {name}: delivered, first rebuild and corrected rebuild under preset {PRESET}; deltas scaled to {DELTA_SCALE:.0f}x the {NOISE_PERCENTILE:.0f}th-percentile noise floor {NOISE[name]:.4f}")
    FIGURES[f"compare_{name}"] = str(figures.publish(fig, RUN.dir("figures") / f"compare_{name}.png", subject=f"the three subjects of {TARGET} through view {name} and the luma change each rebuild made", sidecar={"run_id": RUN.run_id, "view": view, "preset": PRESET, "exposure_time_s": CALIBRATION["exposure_time_s"], "noise_floor": NOISE[name], "delta_scale": DELTA_SCALE, "subjects": {r: {"label": s["label"], "path": str(s["path"]), "closure_sha256": s["closure_sha256"]} for r, s in SUBJECTS.items()}}, dpi=FIGURE_DPI))
    plt.show()
    stage.step(view=name, figure=Path(FIGURES[f"compare_{name}"]).name, first_delta_mean=round(float(first_delta.mean()), 5), fix_delta_mean=round(float(fix_delta.mean()), 5))
stage.done("MEASURED", figures=len(VIEWS))

# %% [markdown]
# ### 5.3 Change Per Component Against The Noise Floor
#
# The mean luma change inside each class of the corrected rebuild, per view, for both rebuild steps, divided by the view's noise floor. A ratio near one is noise; a large ratio on a component the correction targeted is the intended change.

# %%
# tabulate the per-class change of both rebuild steps against the noise floor
stage = report.start("DELTA TABLE", views=len(VIEWS))
delta_rows = []
for view in VIEWS:
    name = view["name"]
    masks = class_masks("corrected", name)
    first_delta = np.abs(luma("first", name) - luma("nasa", name))
    fix_delta = np.abs(luma("corrected", name) - luma("first", name))
    for semantic_class, mask in masks.items():
        if not mask.any():
            continue
        delta_rows.append({"view": name, "class": semantic_class, "pixels": int(mask.sum()), "noise_floor": NOISE[name], "first_vs_delivered": float(first_delta[mask].mean()), "corrected_vs_first": float(fix_delta[mask].mean()), "first_ratio": float(first_delta[mask].mean() / max(NOISE[name], 1e-6)), "correction_ratio": float(fix_delta[mask].mean() / max(NOISE[name], 1e-6))})
    stage.step(view=name, classes=len(masks))
DELTAS = pd.DataFrame(delta_rows)
DELTAS_PATH = RUN.dir("reports") / "deltas.csv"
DELTAS.to_csv(DELTAS_PATH, index=False)
RUN.register(DELTAS_PATH, role="report")
BY_CLASS = DELTAS.groupby("class").agg(pixels=("pixels", "sum"), first_ratio=("first_ratio", "median"), correction_ratio=("correction_ratio", "median")).sort_values("correction_ratio", ascending=False)
display(BY_CLASS)
fig, axis = plt.subplots(figsize=(12, max(3.0, 0.32 * len(BY_CLASS))))
positions = np.arange(len(BY_CLASS))
axis.barh(positions - 0.2, BY_CLASS["first_ratio"], height=0.4, label="first rebuild vs delivered")
axis.barh(positions + 0.2, BY_CLASS["correction_ratio"], height=0.4, label="corrected vs first rebuild", color=figures.ACCENT)
axis.axvline(1.0, color="#e5c07b", linestyle="--", label="noise floor")
axis.set_yticks(positions)
axis.set_yticklabels(BY_CLASS.index, fontsize=8)
axis.set_xscale("log")
axis.set_xlabel("median over views of mean |luma change| / noise floor")
axis.legend(fontsize=8)
axis.set_title(f"{TARGET}: change per component against the render noise floor")
FIGURES["deltas_by_class"] = str(figures.publish(fig, RUN.dir("figures") / "deltas_by_class.png", subject="per-class luma change of both rebuild steps divided by the repeat-render noise floor", sidecar={"run_id": RUN.run_id, "by_class": BY_CLASS.reset_index().to_dict(orient="records"), "noise": NOISE}, dpi=FIGURE_DPI))
plt.show()
stage.done("MEASURED", rows=len(DELTAS), classes=len(BY_CLASS), table=DELTAS_PATH.name)

# %% [markdown]
# ## 6. The Reconstruction Stage By Stage
#
# The chain that built the corrected release, through one view under the same lighting: the delivered model placed in the observatory frame, the rebuilt hierarchy with its source materials, the measured-materials scene, and the certified release package.

# %%
# publish the process strip from the reconstruction stage renders
stage = report.start("PROCESS STRIP", view=PROCESS_VIEW, stages=len(CHAIN))
PROCESS_LABELS = {"raw_aligned": "1. delivered model, observatory frame", "geometry_candidate": "2. rebuilt hierarchy, source materials", "measured_scene": "3. measured families and fixes", "release_package": "4. certified release package"}
fig, axes = plt.subplots(1, len(CHAIN), figsize=(6.2 * len(CHAIN), 4.2))
for axis, product in zip(np.atleast_1d(axes), CHAIN, strict=True):
    axis.imshow(np.load(RUN.dir("renders") / f"process_{product}" / f"{PROCESS_VIEW}__rgb.npy")[..., :3])
    axis.set_title(PROCESS_LABELS[product])
    axis.set_axis_off()
    stage.step(stage_name=product, source=CHAIN[product].name)
fig.suptitle(f"{TARGET} reconstruction, stage by stage, view {PROCESS_VIEW}, preset {PRESET}")
FIGURES["process_strip"] = str(figures.publish(fig, RUN.dir("figures") / "process_strip.png", subject=f"the {TARGET} reconstruction chain's stages through one view", sidecar={"run_id": RUN.run_id, "view": PROCESS_VIEW, "preset": PRESET, "stages": {k: str(v) for k, v in CHAIN.items()}, "chain_attempt": CHAIN_ATTEMPT}, dpi=FIGURE_DPI))
plt.show()
stage.done("MEASURED", stages=len(CHAIN), figure=Path(FIGURES["process_strip"]).name)

# %% [markdown]
# ## 7. Appearance Audit Before & After
#
# Both rebuilds are audited under the appearance audit's exact rules and limits. The first rebuild's findings are the defects the correction was built to remove; the corrected rebuild is expected to carry none.

# %%
# audit both rebuilds and compare their findings by kind
SAMPLER.set_phase("audit")
stage = report.start("AUDIT", subjects=2, spec=SPEC_PATH.name)
SPEC = appearance_spec.load(SPEC_PATH)
AUDITS = {}
for role in ("first", "corrected"):
    AUDITS[role] = appearance_audit.audit(SUBJECTS[role]["path"], evaluable_classes={row["class"] for row in SPEC["bindings"]}, optical_classes=OPTICAL_CLASSES, label_attribute=LABEL_ATTRIBUTE, measured_root=MEASURED_ROOT, library_root=LIBRARY_ROOT, thresholds=THRESHOLDS, shading_network=SHADING_NETWORK if SHADING_NETWORK and SHADING_NETWORK.is_file() else None, spec_bindings=appearance_spec.bindings(SPEC), coated_families=COATED_FAMILIES, faceting_classes=FACETING_CLASSES)
    AUDITS[role].findings.to_csv(RUN.dir("reports") / f"findings_{role}.csv", index=False)
    RUN.register(RUN.dir("reports") / f"findings_{role}.csv", role="report")
    stage.step(role=role, findings=AUDITS[role].summary["findings_total"], meshes=AUDITS[role].summary["meshes"])
kinds = sorted(set(AUDITS["first"].summary["findings_by_kind"]) | set(AUDITS["corrected"].summary["findings_by_kind"]))
AUDIT_TABLE = pd.DataFrame([{"kind": k, "first": AUDITS["first"].summary["findings_by_kind"].get(k, 0), "corrected": AUDITS["corrected"].summary["findings_by_kind"].get(k, 0)} for k in kinds])
AUDIT_TABLE["cleared"] = (AUDIT_TABLE["first"] > 0) & (AUDIT_TABLE["corrected"] == 0)
display(AUDIT_TABLE)
fig, axis = plt.subplots(figsize=(12, max(3.0, 0.4 * len(AUDIT_TABLE))))
positions = np.arange(len(AUDIT_TABLE))
axis.barh(positions - 0.2, np.maximum(AUDIT_TABLE["first"], 0.1), height=0.4, label=SUBJECTS["first"]["label"], color="#ff6b6b")
axis.barh(positions + 0.2, np.maximum(AUDIT_TABLE["corrected"], 0.1), height=0.4, label=SUBJECTS["corrected"]["label"], color=figures.ACCENT)
axis.set_yticks(positions)
axis.set_yticklabels(AUDIT_TABLE["kind"], fontsize=8)
axis.set_xscale("log")
axis.set_xlabel("findings (log), 0.1 drawn where the count is zero")
axis.legend(fontsize=8)
axis.set_title(f"{TARGET}: appearance findings before and after correction")
FIGURES["audit_before_after"] = str(figures.publish(fig, RUN.dir("figures") / "audit_before_after.png", subject="appearance-audit findings per kind in the first and corrected rebuilds", sidecar={"run_id": RUN.run_id, "table": AUDIT_TABLE.to_dict(orient="records"), "first": AUDITS["first"].summary, "corrected": AUDITS["corrected"].summary}, dpi=FIGURE_DPI))
plt.show()
stage.done("MEASURED", first=AUDITS["first"].summary["findings_total"], corrected=AUDITS["corrected"].summary["findings_total"], kinds_cleared=int(AUDIT_TABLE["cleared"].sum()))

# %% [markdown]
# ### 7.1 What Remains
#
# Any finding the corrected rebuild still carries, listed prim by prim; an empty table is the clean result.

# %%
# list every finding left in the corrected rebuild
stage = report.start("REMAINING", findings=AUDITS["corrected"].summary["findings_total"])
REMAINING = AUDITS["corrected"].findings
display(REMAINING.head(40) if len(REMAINING) else pd.DataFrame([{"remaining_findings": 0}]))
for kind, count in REMAINING.groupby("kind").size().items() if len(REMAINING) else []:
    stage.step(kind=kind, count=int(count))
stage.done("MEASURED", remaining=len(REMAINING), clean=len(REMAINING) == 0)

# %% [markdown]
# ## 8. Photo Consistency
#
# For every class whose families cite a photograph, the dominant hues of that photograph are compared with the hue the corrected rebuild renders inside the class mask. This is appearance evidence under one lighting preset, never a calibrated optical measurement.

# %%
# score each class against the dominant hues of the photographs its families cite
SAMPLER.set_phase("photo_consistency")
stage = report.start("PHOTO CONSISTENCY", tolerance_deg=PHOTO_HUE_TOLERANCE_DEG, clusters=PHOTO_HUE_CLUSTERS)
rng = np.random.default_rng(run.PROJECT_SEED)


def hues(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Hues in degrees of the saturated, lit pixels of an RGB array, and the fraction of pixels that qualified."""
    flat = rgb.reshape(-1, 3).astype(np.float64) / 255.0
    hsv = rgb_to_hsv(flat) if len(flat) else np.zeros((0, 3))
    keep = (hsv[:, 1] >= PHOTO_SATURATION_MIN) & (hsv[:, 2] >= PHOTO_VALUE_MIN)
    return hsv[keep, 0] * 360.0, float(keep.mean()) if len(keep) else 0.0


def dominant(values_deg: np.ndarray, clusters: int) -> list[tuple[float, float]]:
    """Seeded k-means on the unit circle: (hue, weight) of each dominant hue."""
    if len(values_deg) < clusters:
        return []
    points = np.c_[np.cos(np.radians(values_deg)), np.sin(np.radians(values_deg))]
    centres = points[rng.choice(len(points), clusters, replace=False)]
    for _ in range(PHOTO_KMEANS_ITERATIONS):
        assign = np.argmax(points @ centres.T, axis=1)
        centres = np.array([points[assign == k].mean(axis=0) if (assign == k).any() else centres[k] for k in range(clusters)])
    return [(float(np.degrees(np.arctan2(c[1], c[0])) % 360.0), float((assign == k).mean())) for k, c in enumerate(centres)]


def angular(a: float, b: float) -> float:
    return float(abs((a - b + 180.0) % 360.0 - 180.0))


photo_sources = {key: Path(source["path"]) for key, source in SPEC["sources"].items() if source.get("kind") == "photo" and source.get("path")}
PHOTO_HUES = {}
for key, path in photo_sources.items():
    image = Image.open(path).convert("RGB")
    image.thumbnail((PHOTO_MAX_EDGE_PX, PHOTO_MAX_EDGE_PX))
    values, fraction = hues(np.asarray(image))
    PHOTO_HUES[key] = {"path": str(path), "saturated_fraction": fraction, "dominant": dominant(values, PHOTO_HUE_CLUSTERS)}
    stage.step(photo=key, saturated_fraction=round(fraction, 3), dominant=[round(h) for h, _ in PHOTO_HUES[key]["dominant"]])
photo_rows = []
render_rgb = {view["name"]: np.load(RUN.dir("renders") / "corrected" / f"{view['name']}__rgb.npy")[..., :3] for view in VIEWS}
for row in SPEC["bindings"]:
    evidence = [key for key in SPEC["families"][row["family"]].get("evidence", []) if key in PHOTO_HUES]
    pixels = np.concatenate([render_rgb[view["name"]][class_masks("corrected", view["name"]).get(row["class"], np.zeros(render_rgb[view["name"]].shape[:2], dtype=bool))] for view in VIEWS]) if VIEWS else np.zeros((0, 3))
    if not evidence or len(pixels) < PHOTO_MIN_PIXELS:
        continue
    rendered, fraction = hues(pixels[rng.choice(len(pixels), min(len(pixels), PHOTO_RENDER_SAMPLE_PX), replace=False)])
    for key in evidence:
        candidates = PHOTO_HUES[key]["dominant"]
        if len(rendered) < PHOTO_MIN_PIXELS or not candidates:
            photo_rows.append({"class": row["class"], "family": row["family"], "photo": key, "verdict": "achromatic", "rendered_hue": None, "nearest_photo_hue": None, "distance_deg": None, "rendered_saturated_fraction": fraction, "photo_saturated_fraction": PHOTO_HUES[key]["saturated_fraction"]})
            continue
        centre = float(np.degrees(np.arctan2(np.sin(np.radians(rendered)).mean(), np.cos(np.radians(rendered)).mean())) % 360.0)
        nearest = min(candidates, key=lambda c: angular(c[0], centre))
        distance = angular(nearest[0], centre)
        photo_rows.append({"class": row["class"], "family": row["family"], "photo": key, "verdict": "consistent" if distance <= PHOTO_HUE_TOLERANCE_DEG else "inconsistent", "rendered_hue": centre, "nearest_photo_hue": nearest[0], "distance_deg": distance, "rendered_saturated_fraction": fraction, "photo_saturated_fraction": PHOTO_HUES[key]["saturated_fraction"]})
PHOTO = pd.DataFrame(photo_rows).drop_duplicates(subset=["class", "family", "photo"]) if photo_rows else pd.DataFrame(columns=["class", "family", "photo", "verdict"])
PHOTO_PATH = RUN.dir("reports") / "photo_consistency.csv"
PHOTO.to_csv(PHOTO_PATH, index=False)
RUN.register(PHOTO_PATH, role="report")
display(PHOTO)
stage.done("MEASURED", pairs=len(PHOTO), consistent=int((PHOTO["verdict"] == "consistent").sum()) if len(PHOTO) else 0, inconsistent=int((PHOTO["verdict"] == "inconsistent").sum()) if len(PHOTO) else 0)

# %% [markdown]
# ### 8.1 Hues Plotted
#
# Each scored pair as the rendered hue against the photograph's dominant hues on the colour wheel, with the tolerance band drawn.

# %%
# plot the rendered hue of every chromatic pair against its photograph's dominant hues
stage = report.start("PHOTO FIGURE", pairs=len(PHOTO))
chromatic = PHOTO[PHOTO["verdict"] != "achromatic"] if len(PHOTO) else PHOTO
fig, axis = plt.subplots(figsize=(12, max(3.0, 0.45 * max(len(chromatic), 1))))
for index, (_, pair) in enumerate(chromatic.iterrows()):
    for hue, weight in PHOTO_HUES[pair["photo"]]["dominant"]:
        axis.scatter(hue, index, s=40 + 400 * weight, color=colorsys.hsv_to_rgb(hue / 360.0, 0.8, 0.9), alpha=0.6)
    axis.scatter(pair["rendered_hue"], index, marker="x", s=120, color="#e8e8e8")
    axis.hlines(index, pair["rendered_hue"] - PHOTO_HUE_TOLERANCE_DEG, pair["rendered_hue"] + PHOTO_HUE_TOLERANCE_DEG, color="#e8e8e8", alpha=0.4)
    stage.step(component=pair["class"], photo=pair["photo"], distance_deg=round(float(pair["distance_deg"]), 1), verdict=pair["verdict"])
axis.set_yticks(range(len(chromatic)))
axis.set_yticklabels([f"{r['class']} / {r['family']} / {r['photo']}" for _, r in chromatic.iterrows()], fontsize=7)
axis.set_xlim(0, 360)
axis.set_xlabel("hue (deg); dots are photo dominant hues sized by weight, crosses the rendered hue with the tolerance band")
axis.set_title(f"{TARGET}: rendered component hue against the cited photographs, tolerance {PHOTO_HUE_TOLERANCE_DEG:.0f} deg")
FIGURES["photo_consistency"] = str(figures.publish(fig, RUN.dir("figures") / "photo_consistency.png", subject="rendered class hue against the dominant hues of the photographs its families cite", sidecar={"run_id": RUN.run_id, "pairs": PHOTO.to_dict(orient="records"), "photos": PHOTO_HUES, "tolerance_deg": PHOTO_HUE_TOLERANCE_DEG, "preset": PRESET}, dpi=FIGURE_DPI))
plt.show()
stage.done("MEASURED", chromatic_pairs=len(chromatic))

# %% [markdown]
# ## 9. Report & Close-Out
#
# ### 9.1 Acceptance
#
# The protocol's six criteria, each computed from this run's own records.

# %%
# evaluate the acceptance criteria
requested_views = {v["name"] for v in VIEWS}
corrected_classes = {c for v in VIEWS for c, m in class_masks("corrected", v["name"]).items() if m.any()}
ACCEPTANCE = pd.DataFrame([
    {"id": "RC-01", "criterion": "subjects digested, the delivered model in the rebuilds' frame, and the side-by-side stage composes all three", "detected": f"subjects={len(SUBJECTS)} scopes={len(SIDE['subjects'])} anonymous={len(SIDE['anonymous_layers'])} cameras={len(SIDE['subjects']) + 1} frame_deviation={FRAME_DEVIATION:.4f}/{FRAME_EXTENT_TOLERANCE}", "passed": len(SUBJECTS) == 3 and len(SIDE["subjects"]) == 3 and not SIDE["anonymous_layers"] and side_code == 0 and FRAME_SHARED},
    {"id": "RC-02", "criterion": "every subject and the repeat render every view", "detected": f"{int((CAPTURE_TABLE['status'] == 'MEASURED').sum())}/{len(CAPTURE_TABLE)} captures measured", "passed": CAPTURES_OK},
    {"id": "RC-03", "criterion": "delta table covers every view and corrected class", "detected": f"views={DELTAS['view'].nunique()}/{len(requested_views)} classes={DELTAS['class'].nunique()}/{len(corrected_classes)}", "passed": set(DELTAS["view"]) == requested_views and set(DELTAS["class"]) == corrected_classes},
    {"id": "RC-04", "criterion": "corrected rebuild carries zero findings and every first-rebuild kind is cleared", "detected": f"corrected={AUDITS['corrected'].summary['findings_total']} kinds_cleared={int(AUDIT_TABLE['cleared'].sum())}/{int((AUDIT_TABLE['first'] > 0).sum())}", "passed": AUDITS["corrected"].summary["findings_total"] == 0 and bool(AUDIT_TABLE.loc[AUDIT_TABLE["first"] > 0, "cleared"].all())},
    {"id": "RC-05", "criterion": "every reconstruction stage renders the process view", "detected": f"{sum(CAPTURES[f'process_{p}'].ok for p in CHAIN)}/{len(CHAIN)}", "passed": all(CAPTURES[f"process_{p}"].ok for p in CHAIN)},
    {"id": "RC-06", "criterion": "at least one class scored against a cited photograph", "detected": f"pairs={len(PHOTO)} chromatic={len(chromatic)}", "passed": len(PHOTO) > 0},
])
display(ACCEPTANCE)
ACCEPTANCE_PATH = RUN.dir("reports") / "acceptance.csv"
ACCEPTANCE.to_csv(ACCEPTANCE_PATH, index=False)
RUN.register(ACCEPTANCE_PATH, role="report")
print(f"[ACCEPTANCE] passed={int(ACCEPTANCE['passed'].sum())}/{len(ACCEPTANCE)} " + " ".join(f"{r.id}={'pass' if r.passed else 'FAIL'}" for r in ACCEPTANCE.itertuples()))

# %% [markdown]
# ### 9.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURES["compute_usage"] = str(figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this stage", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)}))
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH}")

# %% [markdown]
# ### 9.3 Close-Out
#
# What the comparison measured and where the side-by-side stage, the renders, the figures and the tables live; the figures and the stage are the verification assets the published comparison carries.

# %%
# close the run with the verdict and the artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
GREEN = bool(ACCEPTANCE["passed"].all())
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "target": TARGET,
    "chain_attempt": CHAIN_ATTEMPT,
    "subjects": {r: {"label": s["label"], "path": str(s["path"]), "sha256": s["sha256"], "closure_sha256": s["closure_sha256"]} for r, s in SUBJECTS.items()},
    "side_by_side_stage": str(SIDE_STAGE),
    "preset": PRESET,
    "views": sorted(requested_views),
    "noise_floor": NOISE,
    "findings": {"first": AUDITS["first"].summary["findings_total"], "corrected": AUDITS["corrected"].summary["findings_total"]},
    "photo_pairs": {"total": len(PHOTO), "consistent": int((PHOTO["verdict"] == "consistent").sum()) if len(PHOTO) else 0},
    "figures": FIGURES,
    "acceptance_passed": int(ACCEPTANCE["passed"].sum()),
    "acceptance_total": len(ACCEPTANCE),
    "green": GREEN,
    "acceptance_green": GREEN,
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent",
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([{k: v for k, v in SUMMARY.items() if k not in ("figures", "subjects", "noise_floor")}]).T.rename(columns={0: "value"}))
print(f"[CLOSE] target={TARGET} findings_first={SUMMARY['findings']['first']} findings_corrected={SUMMARY['findings']['corrected']} acceptance={SUMMARY['acceptance_passed']}/{SUMMARY['acceptance_total']} summary={SUMMARY_PATH}")
print(f"[{EXPERIMENT} done] status=MEASURED green={GREEN} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
