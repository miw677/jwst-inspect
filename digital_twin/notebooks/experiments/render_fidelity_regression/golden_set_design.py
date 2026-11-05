# %% [markdown]
# # Golden Set Design
#
# Render fidelity regression study, experiment `golden_set_design`, task card G1-18. This run freezes the regression design on one published release, chosen by its target layer. It renders the golden views of every lighting preset the release ships under the release camera, lens, exposure and sample count, measures each preset's launch-to-launch residual with a second launch and freezes per-preset structural similarity, pixel-difference and embedding thresholds from it, pooling the residual of every preset's repeat for a preset that repeats bit for bit, before any fixture is compared; on the fixture preset an anchor that accumulates four times the samples confirms the renderer honours the declared sample count. It then shows the thresholds catch controlled sun, material and geometry changes, fail a missing buffer and a relabel as semantic drift, and place accepted intentional changes in their annotated region. Protocol `research/studies/render_fidelity_regression/protocols/golden_set_design_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Golden Views](#3-golden-views)
# - [4. Fixture Layers](#4-fixture-layers)
# - [5. Renders](#5-renders)
# - [6. Embeddings](#6-embeddings)
# - [7. Noise Floor & Thresholds](#7-noise-floor--thresholds)
# - [8. Evaluation](#8-evaluation)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness. CuPy carries the per-pixel work on the granted device; the embedding network runs in the torch environment as a separate step.

# %%
# imports
import json  # reports, sidecars and records
import os  # environment knobs and attempt binding
import platform  # runtime identity
import shutil  # the missing-buffer fixture copy
import subprocess  # the embedding step in the torch environment
import sys  # interpreter identity
import time  # wall-clock per phase
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
import yaml  # expected-change annotations
from IPython.display import display  # dataframe display
from pxr import Gf, Sdf, Usd, UsdGeom  # fixture layers and their verification

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, imagecompare, perf, regression, renders, renderstage, report, run, telemetry  # harness

try:
    import cupy as cp  # device arrays for per-pixel metrics
    from cupyx.scipy import ndimage as cp_ndimage  # device Gaussian window for structural similarity
except ImportError:
    cp = None
    cp_ndimage = None
from scipy import ndimage as sp_ndimage  # host Gaussian window for the cross-check

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "golden_set_design"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The captures run as container steps inside this allocation, the embedding step runs on the same granted device, and the notebook's own array work runs there too. A missing device stops the run here rather than moving per-pixel work to the host.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"), "helper_says": allocation.budget_from_helper()}]).T.rename(columns={0: "value"}))
DEVICE = bool(GRANTED.in_allocation and GRANTED.device_uuids and cp is not None)
xp = cp if DEVICE else np
GAUSSIAN = cp_ndimage.gaussian_filter if DEVICE else sp_ndimage.gaussian_filter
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
# Every tunable, resolved from the common pipeline layer, the JWST target layer and this experiment's layer, then frozen. A reviewer changes any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve and freeze the configuration
TARGET = os.environ.get("DT_TARGET", "jwst")
# the per-target layer names the release, its views, its coated-mirror shader, its relabel classes and its annotations
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml", TEAM_ROOT / "config" / "targets" / TARGET / f"{EXPERIMENT}.yaml"])
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUN_MODE = K.run_mode
RELEASE_STAGE = K("REGRESSION_RELEASE_STAGE", "/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda", config.as_path)
VIEWS_DIR = K("REGRESSION_VIEWS_DIR", "/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders", config.as_path)
GOLDEN_PRESET = K("REGRESSION_GOLDEN_PRESET", "mirror_specular")
EXPOSURE_RECORD = K("REGRESSION_EXPOSURE_RECORD", "", note="the release's exposure calibration record naming each preset's metering view; empty reads lighting_exposure_v1.json beside the release's validation renders")
FLOOR_RUNS = [Path(p) for p in K("REGRESSION_FLOOR_RUNS", "", config.as_str_list, note="sealed golden_set_design runs, or release_gate_v1 runs with a GATE-10 regression arm, of the same release, by their run directory; their renders of the unchanged release join each preset's floor as repeats captured in another job, because renders inside one job can match bit for bit while another job's differ")]
FLOOR_REGRESSION_SUBDIR = K("REGRESSION_FLOOR_REGRESSION_SUBDIR", "regression", note="the release gate's regression arm under its run's renders/, one folder per preset")
FLOOR_RENDER_SUFFIXES = {suffix.lower() for suffix in K("REGRESSION_FLOOR_RENDER_SUFFIXES", ".usd,.usda,.usdc,.usdz,.mdl,.png,.jpg,.jpeg,.exr,.hdr,.dds,.tga,.tif,.tiff,.ktx", config.as_str_list, note="files a renderer reads from a release root, compared byte for byte between a gate's package and the release")}
FLOOR_SKIP_DIR = K("REGRESSION_FLOOR_SKIP_DIR", "validation_renders", note="the release's own validation renders, outputs the renderer does not read")
FLOOR_ACCEPTED_DIFFS = K("REGRESSION_FLOOR_ACCEPTED_DIFFS", "", config.as_str_list, note="render inputs, relative to the release root, that a gate's package may carry with different bytes, each named after reading the difference")
PRESETS = K("REGRESSION_PRESETS", "", config.as_str_list, note="empty renders a golden set and a repeat for every preset the release's validation renders carry; the fixtures stay on REGRESSION_GOLDEN_PRESET")
VIEW_NAMES = K("REGRESSION_VIEW_NAMES", "", config.as_str_list, test=K("REGRESSION_VIEW_NAMES_TEST", "mirror_face_on,three_quarter_upper,sunshield_top", config.as_str_list))
WIDTH = K("REGRESSION_WIDTH", 1920, int, units="px")
HEIGHT = K("REGRESSION_HEIGHT", 1080, int, units="px")
TOTAL_SPP = K("REGRESSION_TOTAL_SPP", 128, int, test=K("REGRESSION_TOTAL_SPP_TEST", 16, int), units="samples")
ANCHOR_FACTOR = K("REGRESSION_ANCHOR_FACTOR", 4, int, units="ratio")
DETECT_RATIO = K("REGRESSION_DETECT_RATIO", 3.0, float, units="ratio")
THRESHOLD_SCOPE = K("REGRESSION_THRESHOLD_SCOPE", "view", note="view judges each view against its own floor, held at or above the median view's; worst applies the worst view's floor to every view")
RELABEL_MIN_PIXELS = K("REGRESSION_RELABEL_MIN_PIXELS", 0, int, units="px")
TIE_DEPTH_M = K("REGRESSION_TIE_DEPTH_M", 0.0, float, units="m")
SUN_DELTA_DEG = K("REGRESSION_SUN_DELTA_DEG", 2.0, float, units="deg")
ROUGHNESS_FACTOR = K("REGRESSION_ROUGHNESS_FACTOR", 2.0, float, units="ratio")
SEGMENT_PRIM = K("REGRESSION_SEGMENT_PRIM", "/World/PrimaryMirror/Segment_00")
SEGMENT_TILT_DEG = K("REGRESSION_SEGMENT_TILT_DEG", 1.0, float, units="deg")
GOLD_SHADER = K("REGRESSION_GOLD_SHADER", "/World/Looks/MeasuredMaterials/gold_mirror/MdlSurface")
ROUGHNESS_INPUT = K("REGRESSION_ROUGHNESS_INPUT", "reflection_roughness_constant")
SUN_PRIM = K("REGRESSION_SUN_PRIM", "/World/Environment/Sun")
LABEL_FROM = K("REGRESSION_LABEL_FROM", "secondary_mirror")
LABEL_TO = K("REGRESSION_LABEL_TO", "primary_mirror_segment")
LABEL_ATTRIBUTE = K("REGRESSION_LABEL_ATTRIBUTE", "semantics:labels:class")
MISSING_BUFFER = K("REGRESSION_MISSING_BUFFER", "normals")
EXPECTED_CHANGES_PATH = K("REGRESSION_EXPECTED_CHANGES", "config/regression/expected_changes_v1.yaml", PKG_PATH)
REGION_SIGMA_PX = K("REGRESSION_REGION_SIGMA_PX", 1.5, float, units="px")
TILE_PX = K("REGRESSION_TILE_PX", 16, int, units="px")
EMBED_PYTHON = K("REGRESSION_EMBED_PYTHON", "/data/shared/env/miniforge3/envs/jwst-base/bin/python", config.as_path)
EMBED_WEIGHTS = Path(K("REGRESSION_EMBED_WEIGHTS", "/data/shared/assets/digital_twin/resnet50_imagenet1k_weights/versions/v2/resnet50-0676ba61.pth")).expanduser()
EMBED_WEIGHTS_SHA256 = K("REGRESSION_EMBED_WEIGHTS_SHA256", "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a")
EMBED_SHORT_SIDE = K("REGRESSION_EMBED_SHORT_SIDE", 224, int, units="px")
EMBED_BATCH = K("REGRESSION_EMBED_BATCH", 12, int, units="views")
EMBED_PRECISION = K("REGRESSION_EMBED_PRECISION", "fp32", note="fp32 turns off TF32 for convolutions and matmuls so the embedding floor does not depend on the card's default reduced-precision path; tf32 leaves the defaults")
CAPTURE_WORKERS = K("REGRESSION_CAPTURE_WORKERS", 1, int, units="workers")
REQUIRED_MIB = K("REGRESSION_REQUIRED_MIB", 6300, int, units="MiB")
CAPTURE_TIMEOUT_S = K("REGRESSION_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
ANNOTATORS = K("REGRESSION_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
CACHE_ENABLED = K("REGRESSION_CACHE_ENABLED", True, config.as_bool)
VARIANT_PRIM = K("OPTICS_VARIANT_PRIM", "/World/Environment")
VARIANT_SET = K("OPTICS_VARIANT_SET", "lighting")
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
display(pd.DataFrame(K.rows()))
QUANTUM = 1.0 / 255.0
REQUIRED_BUFFERS = set(ANNOTATORS.split(","))
print(f"[PARAMS frozen] run_mode={RUN_MODE} target={TARGET} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} fixture_preset={GOLDEN_PRESET} presets={PRESETS or 'all'} spp={TOTAL_SPP} anchor_spp={TOTAL_SPP * ANCHOR_FACTOR} detect_ratio={DETECT_RATIO} sun_deg={SUN_DELTA_DEG} roughness_x={ROUGHNESS_FACTOR} tilt_deg={SEGMENT_TILT_DEG}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory under the attempt so every table, figure, layer and render registers against one run id.

# %%
# open the run this experiment writes through
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("renders", "usd", "fixtures", "embeddings"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')}")

# %% [markdown]
# ## 3. Golden Views
#
# ### 3.1 Release Views, Lens & Exposure
#
# Each preset's published capture report supplies every camera pose, the lens and the calibrated exposure. The report's exposure contract is checked against the frozen knobs before anything renders, and a preset renders at one exposure for all its views, as it was published. The release's calibration record names the view each preset's exposure was metered on; the capture's exposure probe reads that view, which a reduced view list always keeps, because a probe on a view the preset's sun leaves dark is inconclusive.

# %%
# read every preset's published views and check their contract
SAMPLER.set_phase("golden_views")
ALL_PRESETS = PRESETS or sorted(path.parent.name for path in VIEWS_DIR.glob("*/capture_report.json"))
EXPOSURE_RECORD_PATH = Path(EXPOSURE_RECORD) if EXPOSURE_RECORD else VIEWS_DIR.parent / "lighting_exposure_v1.json"
PRESET_CALIBRATION = {preset: json.loads(EXPOSURE_RECORD_PATH.read_text(encoding="utf-8"))["presets"][preset]["calibration_view"] for preset in ALL_PRESETS}
print(f"[GOLDEN calibration] record={EXPOSURE_RECORD_PATH} views={PRESET_CALIBRATION}")
if GOLDEN_PRESET not in ALL_PRESETS:
    raise RuntimeError(f"the fixture preset {GOLDEN_PRESET!r} is not among the presets rendered: {ALL_PRESETS}")
stage = report.start("GOLDEN", views_dir=str(VIEWS_DIR), presets=",".join(ALL_PRESETS), names=",".join(VIEW_NAMES) or "all")
PRESET_VIEWS, rows = {}, []
for preset in report.track(stage, ALL_PRESETS, total=len(ALL_PRESETS)):
    report_path = VIEWS_DIR / preset / "capture_report.json"
    published = renders.read_capture_report(report_path)
    views = []
    for capture in published["captures"]:
        if VIEW_NAMES and capture["view"] not in VIEW_NAMES and capture["view"] != PRESET_CALIBRATION[preset]:
            continue
        exposure_block = capture["exposure"]
        mismatch = {key: (exposure_block[key], expected) for key, expected in (("tonemap_op", EXPOSURE_TONEMAP_OP), ("film_iso", EXPOSURE_FILM_ISO), ("f_number", EXPOSURE_F_NUMBER), ("responsivity", EXPOSURE_RESPONSIVITY), ("srgb_to_gamma", EXPOSURE_SRGB_TO_GAMMA)) if exposure_block[key] != expected}
        if mismatch or bool(capture["denoiser"]) != RENDER_DENOISER or capture["renderer"] != "PathTracing":
            raise RuntimeError(f"{report_path} view {capture['view']} was rendered under a different contract: {mismatch} denoiser={capture['denoiser']} renderer={capture['renderer']}")
        # the lens travels with the pose: the capture default differs from the published camera
        view = {"name": capture["view"], "position": capture["position"], "look_at": capture["look_at"], "exposure_time_s": float(exposure_block["exposure_time_s"]), "focal_length_mm": float(capture["focal_length_mm"]), "horizontal_aperture_mm": float(capture["horizontal_aperture_mm"]), "variant": {"set": VARIANT_SET, "selection": preset}}
        if capture.get("up"):
            view["up"] = capture["up"]
        views.append(view)
        rows.append({"preset": preset, "view": capture["view"], "exposure_time_s": view["exposure_time_s"], "focal_length_mm": view["focal_length_mm"], "horizontal_aperture_mm": view["horizontal_aperture_mm"], "published_spp": capture["total_spp"], "px": f"{capture['width']}x{capture['height']}"})
    if not views:
        raise RuntimeError(f"no published views in {report_path} match {VIEW_NAMES or 'all'}")
    if PRESET_CALIBRATION[preset] not in {v["name"] for v in views}:
        raise RuntimeError(f"preset {preset!r} was metered on {PRESET_CALIBRATION[preset]!r}, which its published capture report does not carry")
    exposures = sorted({v["exposure_time_s"] for v in views})
    if len(exposures) != 1:
        raise RuntimeError(f"preset {preset!r} was published at {len(exposures)} exposures {exposures}; a launch renders one fixed exposure")
    PRESET_VIEWS[preset] = views
    stage.step(preset=preset, views=len(views), exposure_time_s=exposures[0], calibration_view=PRESET_CALIBRATION[preset])
GOLDEN_VIEWS = PRESET_VIEWS[GOLDEN_PRESET]
GOLDEN_TABLE = pd.DataFrame(rows)
display(GOLDEN_TABLE)
stage.done("MEASURED", views=len(GOLDEN_TABLE), presets=len(PRESET_VIEWS), fixture_preset=GOLDEN_PRESET, published_spp=sorted(set(GOLDEN_TABLE["published_spp"])), run_spp=TOTAL_SPP)

# %% [markdown]
# ### 3.2 Expected-Change Annotations
#
# The annotations name, per fixture arm, the reason and the region a detected change must land in. An arm without an annotation is a regression when flagged.

# %%
# load the expected-change annotations
EXPECTED = {entry["arm"]: entry for entry in yaml.safe_load(EXPECTED_CHANGES_PATH.read_text(encoding="utf-8"))["changes"]}
display(pd.DataFrame([{"arm": arm, "reason": e["reason"], "classes": ",".join(e["region"].get("classes", [])), "prims": ",".join(e["region"].get("prims", []))} for arm, e in EXPECTED.items()]))
print(f"[EXPECTED] annotations={len(EXPECTED)} arms={','.join(EXPECTED)} source={EXPECTED_CHANGES_PATH}")

# %% [markdown]
# ## 4. Fixture Layers
#
# Each fixture is one override layer composed over the untouched release as a stronger sublayer, so its local opinion wins over the variant and reference opinions beneath it. Every override is read back through composition and checked against what it was meant to change.
#
# ### 4.1 Composition Helpers

# %%
# author an override layer and compose it over the release
def fixture_stage(arm: str, author) -> Path:
    """Write one fixture layer with the given authoring callback and a stage that sublayers it over the release."""
    layer_path = RUN.dir("usd") / f"fixture_{arm}.usda"
    layer = Sdf.Layer.CreateNew(str(layer_path))
    layer.documentation = f"golden_set_design fixture {arm}, run {RUN.run_id}; composes over {RELEASE_STAGE}"
    author(layer)
    layer.Save()
    stage_path = RUN.dir("usd") / f"stage_{arm}.usda"
    # stage metadata is read from the root layer only, so the wrapper carries the release's axis and units itself
    release = Usd.Stage.Open(str(RELEASE_STAGE))
    wrapper = Usd.Stage.CreateNew(str(stage_path))
    wrapper.GetRootLayer().subLayerPaths = [str(layer_path.resolve()), str(Path(RELEASE_STAGE).resolve())]
    UsdGeom.SetStageUpAxis(wrapper, UsdGeom.GetStageUpAxis(release))
    UsdGeom.SetStageMetersPerUnit(wrapper, UsdGeom.GetStageMetersPerUnit(release))
    wrapper.SetDefaultPrim(wrapper.GetPrimAtPath(str(release.GetDefaultPrim().GetPath())))
    wrapper.GetRootLayer().Save()
    RUN.register(layer_path, role="usd")
    RUN.register(stage_path, role="usd")
    return stage_path

def over_attribute(layer: Sdf.Layer, prim_path: str, name: str, type_name, value) -> None:
    """Author one attribute value as an over in the layer."""
    spec = Sdf.CreatePrimInLayer(layer, prim_path)
    spec.specifier = Sdf.SpecifierOver
    attr = spec.attributes.get(name) or Sdf.AttributeSpec(spec, name, type_name)
    attr.default = value

def select_preset(st: Usd.Stage) -> Usd.Stage:
    """Select the golden preset on the stage's session layer, so no published layer is edited even in memory."""
    with Usd.EditContext(st, st.GetSessionLayer()):
        st.GetPrimAtPath(VARIANT_PRIM).GetVariantSets().GetVariantSet(VARIANT_SET).SetVariantSelection(GOLDEN_PRESET)
    return st

RELEASE = select_preset(Usd.Stage.Open(str(RELEASE_STAGE)))
if RELEASE.GetRootLayer().dirty:
    raise RuntimeError(f"the release root layer {RELEASE_STAGE} was edited in memory; fixtures must author only their own layers")
report.defined("FIXTURE HELPERS", functions="fixture_stage,over_attribute,select_preset", release=str(RELEASE_STAGE), preset=GOLDEN_PRESET)
print(f"[FIXTURE helpers] release={RELEASE_STAGE} default_prim={RELEASE.GetDefaultPrim().GetPath()} up={UsdGeom.GetStageUpAxis(RELEASE)} mpu={UsdGeom.GetStageMetersPerUnit(RELEASE)} preset={GOLDEN_PRESET}")

# %% [markdown]
# ### 4.2 Sun Fixture
#
# The preset sun rotated about the world up axis. The check reads the light's world direction before and after and confirms the angle between them and the unchanged elevation.

# %%
# rotate the preset sun about world up and verify the direction change
sun = RELEASE.GetPrimAtPath(SUN_PRIM)
parent_rotation = UsdGeom.Xformable(sun.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractRotationMatrix()
if not Gf.IsClose(parent_rotation, Gf.Matrix3d(1.0), 1e-9):
    raise RuntimeError(f"{sun.GetParent().GetPath()} carries a rotation; the sun fixture rotates the light in its parent frame and needs an identity parent")
orient_attr = sun.GetAttribute("xformOp:orient")
q = orient_attr.Get()
golden_rotation = Gf.Rotation(Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary())))
fixture_rotation = golden_rotation * Gf.Rotation(Gf.Vec3d(0, 0, 1), SUN_DELTA_DEG)
fq = fixture_rotation.GetQuat()
SUN_STAGE = fixture_stage("sun", lambda layer: over_attribute(layer, SUN_PRIM, "xformOp:orient", Sdf.ValueTypeNames.Quatf, Gf.Quatf(fq.GetReal(), Gf.Vec3f(fq.GetImaginary()))))
def light_direction(stage_path: Path) -> Gf.Vec3d:
    """World direction a distant light emits along (its local minus z) in the golden preset."""
    st = select_preset(Usd.Stage.Open(str(stage_path)))
    m = UsdGeom.Xformable(st.GetPrimAtPath(SUN_PRIM)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return m.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
d_golden, d_fixture = light_direction(RELEASE_STAGE), light_direction(SUN_STAGE)
SUN_CHECK = {"angle_deg": float(np.degrees(np.arccos(np.clip(Gf.Dot(d_golden, d_fixture), -1.0, 1.0)))), "elevation_change": float(d_fixture[2] - d_golden[2]), "golden_direction": list(d_golden), "fixture_direction": list(d_fixture)}
horizontal = float(np.hypot(d_golden[0], d_golden[1]))
expected_angle = float(np.degrees(np.arccos(np.clip(1 - horizontal**2 * (1 - np.cos(np.radians(SUN_DELTA_DEG))), -1.0, 1.0))))
if abs(SUN_CHECK["elevation_change"]) > 1e-6 or abs(SUN_CHECK["angle_deg"] - expected_angle) > 1e-3:
    raise RuntimeError(f"the sun fixture did not rotate about world up by {SUN_DELTA_DEG} deg: {SUN_CHECK} expected_angle={expected_angle}")
display(pd.DataFrame([{"azimuth_delta_deg": SUN_DELTA_DEG, "expected_angle_deg": expected_angle, **SUN_CHECK}]))
print(f"[FIXTURE sun] stage={SUN_STAGE.name} azimuth_delta_deg={SUN_DELTA_DEG} direction_angle_deg={SUN_CHECK['angle_deg']:.4f} expected={expected_angle:.4f} elevation_change={SUN_CHECK['elevation_change']:.2e}")

# %% [markdown]
# ### 4.3 Material Fixture
#
# The gold mirror's roughness raised by the configured factor, capped at one, read back through composition.

# %%
# raise the gold roughness and verify it resolves
v1_roughness = float(RELEASE.GetPrimAtPath(GOLD_SHADER).GetAttribute(f"inputs:{ROUGHNESS_INPUT}").Get())
fixture_roughness = min(1.0, v1_roughness * ROUGHNESS_FACTOR)
ROUGH_STAGE = fixture_stage("gold_roughness", lambda layer: over_attribute(layer, GOLD_SHADER, f"inputs:{ROUGHNESS_INPUT}", Sdf.ValueTypeNames.Float, fixture_roughness))
rough_check = Usd.Stage.Open(str(ROUGH_STAGE))
resolved = float(rough_check.GetPrimAtPath(GOLD_SHADER).GetAttribute(f"inputs:{ROUGHNESS_INPUT}").Get())
if not np.isclose(resolved, fixture_roughness, atol=1e-6):
    raise RuntimeError(f"the roughness override did not resolve: authored {fixture_roughness} resolved {resolved}")
display(pd.DataFrame([{"shader": GOLD_SHADER, "input": ROUGHNESS_INPUT, "v1": v1_roughness, "fixture": fixture_roughness, "resolved": resolved}]))
print(f"[FIXTURE roughness] stage={ROUGH_STAGE.name} v1={v1_roughness:.4f} fixture={fixture_roughness:.4f} resolved={resolved:.4f}")

# %% [markdown]
# ### 4.4 Geometry Fixture
#
# One primary mirror segment tilted about its own local x axis through the centre of its local bound. The check confirms the centre stays put and the segment's normal turns by the configured angle.

# %%
# tilt one segment about its own centre and verify the pose change
segment = RELEASE.GetPrimAtPath(SEGMENT_PRIM)
transform_attr = segment.GetAttribute("xformOp:transform")
m_local = transform_attr.Get()
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
centre = bbox.ComputeUntransformedBound(segment).ComputeAlignedRange().GetMidpoint()
tilt = Gf.Matrix4d().SetTranslate(-centre) * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), SEGMENT_TILT_DEG)) * Gf.Matrix4d().SetTranslate(centre)
m_fixture = tilt * m_local
TILT_STAGE = fixture_stage("segment_tilt", lambda layer: over_attribute(layer, SEGMENT_PRIM, "xformOp:transform", Sdf.ValueTypeNames.Matrix4d, m_fixture))
def segment_pose(stage_path: Path) -> tuple[Gf.Vec3d, Gf.Vec3d]:
    """World centre of the segment's local bound and its world local-z axis."""
    st = Usd.Stage.Open(str(stage_path))
    prim = st.GetPrimAtPath(SEGMENT_PRIM)
    world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return world.Transform(centre), world.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
c_golden, n_golden = segment_pose(RELEASE_STAGE)
c_fixture, n_fixture = segment_pose(TILT_STAGE)
TILT_CHECK = {"centre_shift_m": float((c_fixture - c_golden).GetLength()), "normal_turn_deg": float(np.degrees(np.arccos(np.clip(Gf.Dot(n_golden, n_fixture), -1.0, 1.0))))}
if TILT_CHECK["centre_shift_m"] > 1e-6 or abs(TILT_CHECK["normal_turn_deg"] - SEGMENT_TILT_DEG) > 1e-3:
    raise RuntimeError(f"the segment fixture did not tilt {SEGMENT_PRIM} by {SEGMENT_TILT_DEG} deg about its centre: {TILT_CHECK}")
display(pd.DataFrame([{"prim": SEGMENT_PRIM, "tilt_deg": SEGMENT_TILT_DEG, **TILT_CHECK}]))
print(f"[FIXTURE tilt] stage={TILT_STAGE.name} prim={SEGMENT_PRIM} centre_shift_m={TILT_CHECK['centre_shift_m']:.2e} normal_turn_deg={TILT_CHECK['normal_turn_deg']:.4f}")

# %% [markdown]
# ### 4.5 Label Fixture
#
# Every prim labelled with the source class relabelled with the target class, geometry and materials untouched.

# %%
# relabel one class and verify every relabelled prim resolves
relabel = []
stage = report.start("RELABEL", attribute=LABEL_ATTRIBUTE, source=LABEL_FROM, target=LABEL_TO)
for prim in report.track(stage, list(RELEASE.Traverse()), every=1000):
    attr = prim.GetAttribute(LABEL_ATTRIBUTE)
    if attr and attr.HasValue() and LABEL_FROM in list(attr.Get() or []):
        relabel.append((str(prim.GetPath()), attr.GetTypeName(), [LABEL_TO if v == LABEL_FROM else v for v in attr.Get()]))
if not relabel:
    raise RuntimeError(f"no prim carries {LABEL_ATTRIBUTE}={LABEL_FROM}; the label fixture has nothing to change")
def author_labels(layer: Sdf.Layer) -> None:
    """Over every relabelled prim's class attribute."""
    for path, type_name, values in relabel:
        over_attribute(layer, path, LABEL_ATTRIBUTE, type_name, values)
LABEL_STAGE = fixture_stage("label_drift", author_labels)
label_check = Usd.Stage.Open(str(LABEL_STAGE))
unresolved = [path for path, _, values in relabel if list(label_check.GetPrimAtPath(path).GetAttribute(LABEL_ATTRIBUTE).Get()) != values]
if unresolved:
    raise RuntimeError(f"{len(unresolved)} relabelled prims did not resolve: {unresolved[:5]}")
stage.done("MEASURED", relabelled_prims=len(relabel), stage_path=LABEL_STAGE.name)
print(f"[FIXTURE labels] stage={LABEL_STAGE.name} relabelled_prims={len(relabel)} from={LABEL_FROM} to={LABEL_TO}")

# %% [markdown]
# ## 5. Renders
#
# ### 5.1 Arms, Plan & Budget
#
# Every arm renders the same golden views at the same exposure and lens on the same device. The budget is asserted before the first capture; a shortfall blocks this section and never trims views, samples or resolution.

# %%
# declare every arm and assert the allocation carries the configured concurrency
SAMPLER.set_phase("render_plan")
ARMS = {
    "golden": {"stage": RELEASE_STAGE, "spp": TOTAL_SPP, "preset": GOLDEN_PRESET},
    "repeat": {"stage": RELEASE_STAGE, "spp": TOTAL_SPP, "preset": GOLDEN_PRESET},
    "anchor": {"stage": RELEASE_STAGE, "spp": TOTAL_SPP * ANCHOR_FACTOR, "preset": GOLDEN_PRESET},
    "sun": {"stage": SUN_STAGE, "spp": TOTAL_SPP, "preset": GOLDEN_PRESET},
    "gold_roughness": {"stage": ROUGH_STAGE, "spp": TOTAL_SPP, "preset": GOLDEN_PRESET},
    "segment_tilt": {"stage": TILT_STAGE, "spp": TOTAL_SPP, "preset": GOLDEN_PRESET},
    "label_drift": {"stage": LABEL_STAGE, "spp": TOTAL_SPP, "preset": GOLDEN_PRESET},
}
# every other preset the release ships gets its own golden set and repeat, so its thresholds come from its own noise
for preset in ALL_PRESETS:
    if preset != GOLDEN_PRESET:
        ARMS[f"golden__{preset}"] = {"stage": RELEASE_STAGE, "spp": TOTAL_SPP, "preset": preset}
        ARMS[f"repeat__{preset}"] = {"stage": RELEASE_STAGE, "spp": TOTAL_SPP, "preset": preset}
# an earlier sealed run's renders of the unchanged release are repeats captured in another job, loaded and never rendered
FLOOR_RUN_IDS = {}
floor_stage = report.start("FLOOR RUNS", runs=len(FLOOR_RUNS), accepted_diffs=",".join(FLOOR_ACCEPTED_DIFFS) or "none")
for number, floor_run in enumerate(report.track(floor_stage, FLOOR_RUNS, total=len(FLOOR_RUNS)), start=1):
    index_path = floor_run / "reports" / "golden_index.json"
    if index_path.exists():
        floor_index = json.loads(index_path.read_text(encoding="utf-8"))
        mismatch = {key: (floor_index[key], expected) for key, expected in (("release_stage", str(RELEASE_STAGE)), ("spp", TOTAL_SPP), ("width", WIDTH), ("height", HEIGHT)) if floor_index[key] != expected}
        if mismatch:
            raise RuntimeError(f"floor run {floor_run} rendered another configuration: {mismatch}")
        for preset in ALL_PRESETS:
            entry = floor_index["presets"].get(preset)
            if entry is None or float(entry["exposure_time_s"]) != float(PRESET_VIEWS[preset][0]["exposure_time_s"]):
                raise RuntimeError(f"floor run {floor_run} carries no golden set of {preset!r} at exposure {PRESET_VIEWS[preset][0]['exposure_time_s']}: {entry and entry['exposure_time_s']}")
            ARMS[f"xjob{number}__{preset}"] = {"stage": RELEASE_STAGE, "spp": TOTAL_SPP, "preset": preset, "external": floor_run / entry["golden"]}
        FLOOR_RUN_IDS[str(floor_run)] = {"run_id": floor_index["run_id"], "kind": "golden_set_design", "differing_render_files": []}
        continue
    # a release gate run of the same release: its GATE-10 regression arm renders each preset at the golden set's views, exposure, samples and frame size
    regression_dir = floor_run / "renders" / FLOOR_REGRESSION_SUBDIR
    if not regression_dir.is_dir():
        raise RuntimeError(f"floor run {floor_run} has neither {index_path} nor a regression arm at {regression_dir}")
    floor_stages = set()
    for preset in ALL_PRESETS:
        floor_report = renders.read_capture_report(regression_dir / preset / "capture_report.json")
        expected_views = [v["name"] for v in PRESET_VIEWS[preset]]
        mismatch = {key: (floor_report[key], expected) for key, expected in (("total_spp", TOTAL_SPP), ("width", WIDTH), ("height", HEIGHT)) if floor_report[key] != expected}
        floor_views = [capture["view"] for capture in floor_report["captures"]]
        floor_exposures = sorted({float(capture["exposure"]["exposure_time_s"]) for capture in floor_report["captures"]})
        if mismatch or sorted(floor_views) != sorted(expected_views) or floor_exposures != [float(PRESET_VIEWS[preset][0]["exposure_time_s"])]:
            raise RuntimeError(f"floor run {floor_run} rendered {preset!r} under another configuration: {mismatch} views={floor_views} exposures={floor_exposures}")
        floor_stages.add(floor_report["stage"])
        ARMS[f"xjob{number}__{preset}"] = {"stage": RELEASE_STAGE, "spp": TOTAL_SPP, "preset": preset, "external": regression_dir / preset}
    if len(floor_stages) != 1:
        raise RuntimeError(f"floor run {floor_run} rendered its presets from {len(floor_stages)} stages: {sorted(floor_stages)}")
    # the gate renders its own package of the release; every file a renderer reads must match the release byte for byte unless named in REGRESSION_FLOOR_ACCEPTED_DIFFS
    floor_root, release_root = Path(floor_stages.pop()).parent, RELEASE_STAGE.parent
    def render_files(root: Path) -> dict:
        """Map each render input under a release root to its sha256."""
        return {str(p.relative_to(root)): run.sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in FLOOR_RENDER_SUFFIXES and FLOOR_SKIP_DIR not in p.relative_to(root).parts}
    floor_files, release_files = render_files(floor_root), render_files(release_root)
    differing = sorted(name for name in set(floor_files) | set(release_files) if floor_files.get(name) != release_files.get(name))
    unaccepted = [name for name in differing if name not in FLOOR_ACCEPTED_DIFFS]
    if unaccepted:
        raise RuntimeError(f"floor run {floor_run} rendered a package that differs from {release_root} in render inputs {unaccepted}; name each in REGRESSION_FLOOR_ACCEPTED_DIFFS only after reading the difference")
    print(f"[FLOOR RUNS] {floor_run.name}: release gate regression arm, {len(release_files)} render inputs compared, differing={differing or 'none'} (accepted)")
    FLOOR_RUN_IDS[str(floor_run)] = {"run_id": floor_run.name, "kind": "release_gate_regression_arm", "differing_render_files": differing}
floor_stage.done("VALIDATED" if FLOOR_RUNS else "SKIPPED", arms=sum("external" in spec for spec in ARMS.values()))
print(f"[FLOOR RUNS] runs={len(FLOOR_RUNS)} arms={sum('external' in spec for spec in ARMS.values())} ids={[v['run_id'] for v in FLOOR_RUN_IDS.values()] or 'none'}")


def golden_arm(arm: str) -> str:
    """The golden arm an arm is compared with: the golden set of its own preset."""
    preset = ARMS[arm]["preset"]
    return "golden" if preset == GOLDEN_PRESET else f"golden__{preset}"


def arm_views(arm: str) -> list[dict]:
    """The published views an arm renders, those of its preset."""
    return PRESET_VIEWS[ARMS[arm]["preset"]]


PLAN = pd.DataFrame([{"arm": arm, "preset": spec["preset"], "views": len(PRESET_VIEWS[spec["preset"]]), "spp": spec["spp"], "frame_equivalents": len(PRESET_VIEWS[spec["preset"]]) * spec["spp"] / TOTAL_SPP, "stage": Path(spec["stage"]).name, "annotated": arm in EXPECTED} for arm, spec in ARMS.items()])
display(PLAN)
RENDER_BLOCKER = ""
try:
    allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} concurrent golden-set capture(s) at {WIDTH}x{HEIGHT}")
except allocation.AllocationError as exc:
    RENDER_BLOCKER = str(exc)
print(f"[PLAN] arms={len(ARMS)} frames={int(PLAN['views'].sum())} frame_equivalents={PLAN['frame_equivalents'].sum():.0f} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB * CAPTURE_WORKERS} granted_mib={GRANTED.budget_mib} blocker={RENDER_BLOCKER or 'none'}")

# %% [markdown]
# ### 5.2 Capture
#
# One Kit launch per arm. The repeat is a separate launch of the identical configuration. The capture cache lives inside this attempt, so a resumed run reuses finished arms and reports them as cached rather than rendered.

# %%
# render every arm as an in-allocation container step
SAMPLER.set_phase("capture")
RESULTS = {}
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
if RENDER_BLOCKER:
    report.blocked("CAPTURE", "admission_failed", detail=RENDER_BLOCKER)
else:
    requests = {
        arm: {
            "name": f"golden_{arm}", "stage_path": Path(spec["stage"]), "views": arm_views(arm), "out_dir": RUN.dir("renders") / arm, "log_path": RUN.dir("logs") / f"capture_{arm}.log",
            "width": WIDTH, "height": HEIGHT, "total_spp": spec["spp"], "knobs": K.values(), "exposure_mode": "fixed", "exposure_time_s": float(arm_views(arm)[0]["exposure_time_s"]), "calibration_view": PRESET_CALIBRATION[spec["preset"]],
            "annotators": ANNOTATORS, "timeout_s": CAPTURE_TIMEOUT_S, "cache": CACHE, "extra_flags": ["--variant-prim", VARIANT_PRIM, *(["--accumulate-total"] if arm == "anchor" else [])],
        }
        for arm, spec in ARMS.items() if "external" not in spec
    }
    RESULTS = renderstage.capture_many(requests, workers=CAPTURE_WORKERS)
    RESULTS.update({arm: renderstage.CaptureResult("CACHED", Path(spec["external"]), Path(spec["external"]) / "capture_report.json", reason=f"renders of the unchanged release loaded from floor run {spec['external']}") for arm, spec in ARMS.items() if "external" in spec})
CAPTURE_TABLE = pd.DataFrame([{"arm": arm, "status": res.status, "views": res.report.get("views", 0), "elapsed_s": round(res.elapsed_s, 1), "reason": res.reason or "", "log": str(res.log_path or "")} for arm, res in RESULTS.items()])
display(CAPTURE_TABLE)
FAILED_ARMS = [arm for arm, res in RESULTS.items() if not res.ok]
print(f"[CAPTURE] arms={len(RESULTS)} ok={sum(r.ok for r in RESULTS.values())} failed={FAILED_ARMS or 'none'}")
if RENDER_BLOCKER or FAILED_ARMS:
    raise RuntimeError(f"golden-set captures did not complete: blocker={RENDER_BLOCKER or 'none'} failed={FAILED_ARMS}; see the capture logs above")

# %% [markdown]
# ### 5.3 Camera & Buffers
#
# Every rendered view must carry the published pose and lens, its sidecar and every requested buffer. The frames load onto the device once here for the metrics that follow.

# %%
# check camera and buffers of every view, and load rgb, labels and segmentation onto the device
SAMPLER.set_phase("load")
inventory_rows, camera_drift = [], []
FRAMES = {}
stage = report.start("LOAD", arms=len(ARMS), views=sum(len(arm_views(a)) for a in ARMS), device=DEVICE)
for arm in report.track(stage, list(ARMS), total=len(ARMS)):
    out_dir = RESULTS[arm].out_dir
    for view in arm_views(arm):
        inventory = regression.view_inventory(out_dir, view["name"])
        missing = regression.missing_buffers(inventory["present"], REQUIRED_BUFFERS, sidecar=inventory["sidecar"])
        inventory_rows.append({"arm": arm, "view": view["name"], "sidecar": inventory["sidecar"], "buffers": len(inventory["present"]), "missing": ",".join(missing)})
        if missing:
            continue
        loaded = renders.load_view(out_dir, view["name"])
        rendered = loaded["sidecar"]
        drift = {key: (rendered.get(key), view[key]) for key in ("focal_length_mm", "horizontal_aperture_mm") if not np.isclose(float(rendered.get(key, np.nan)), view[key])}
        drift.update({key: (rendered.get(key), view[key]) for key in ("position", "look_at") if not np.allclose(rendered.get(key), view[key])})
        if drift:
            camera_drift.append({"arm": arm, "view": view["name"], **{k: str(v) for k, v in drift.items()}})
        annotators = (loaded["labels"] or {}).get("annotators") or {}
        FRAMES[(arm, view["name"])] = {
            "rgb": xp.asarray(loaded["arrays"]["rgb"]),
            "semantic": xp.asarray(loaded["arrays"]["semantic_segmentation"]),
            "instance": xp.asarray(loaded["arrays"]["instance_segmentation"]),
            "distance": xp.asarray(loaded["arrays"]["distance_to_camera"]),
            "semantic_labels": (annotators.get("semantic_segmentation") or {}).get("idToLabels", {}),
            "instance_labels": (annotators.get("instance_segmentation") or {}).get("idToLabels", {}),
            "rgb_path": out_dir / rendered["buffers"]["rgb"]["path"],
        }
INVENTORY = pd.DataFrame(inventory_rows)
if camera_drift:
    display(pd.DataFrame(camera_drift))
    raise RuntimeError(f"{len(camera_drift)} rendered views do not carry the published camera; the comparison would mix fields of view")
display(INVENTORY.groupby("arm", as_index=False).agg(views=("view", "count"), incomplete=("missing", lambda s: int((s != "").sum()))))
INVENTORY_PATH = RUN.write_text(RUN.dir("reports") / "inventory.csv", INVENTORY.to_csv(index=False), role="table")
stage.done("MEASURED", views=len(INVENTORY), loaded=len(FRAMES), incomplete=int((INVENTORY["missing"] != "").sum()), camera_drift=len(camera_drift), table=INVENTORY_PATH.name)

# %% [markdown]
# ### 5.4 Missing-Buffer Fixture
#
# A copy of the repeat set with one buffer removed from its first view: a fixture on disk that the buffer check must fail.

# %%
# duplicate the repeat set, remove one buffer from its first view and inventory the duplicate
FIXTURE_DIR = RUN.dir("fixtures") / "missing_buffer"
if FIXTURE_DIR.exists():
    shutil.rmtree(FIXTURE_DIR)
shutil.copytree(RESULTS["repeat"].out_dir, FIXTURE_DIR)
victim = GOLDEN_VIEWS[0]["name"]
victim_sidecar = json.loads((FIXTURE_DIR / f"{victim}.sidecar.json").read_text(encoding="utf-8"))
removed = FIXTURE_DIR / victim_sidecar["buffers"][MISSING_BUFFER]["path"]
removed.unlink()
MISSING_ROWS = []
stage = report.start("MISSING BUFFER", views=len(GOLDEN_VIEWS), removed=MISSING_BUFFER)
for view in report.track(stage, GOLDEN_VIEWS, total=len(GOLDEN_VIEWS)):
    inventory = regression.view_inventory(FIXTURE_DIR, view["name"])
    MISSING_ROWS.append({"view": view["name"], "missing": ",".join(regression.missing_buffers(inventory["present"], REQUIRED_BUFFERS, sidecar=inventory["sidecar"]))})
MISSING_TABLE = pd.DataFrame(MISSING_ROWS)
display(MISSING_TABLE[MISSING_TABLE["missing"] != ""])
MISSING_FAILED = bool((MISSING_TABLE["missing"] != "").any())
stage.done("MEASURED", views_failing=int((MISSING_TABLE["missing"] != "").sum()), check_failed=MISSING_FAILED)
print(f"[FIXTURE missing_buffer] copied={FIXTURE_DIR} removed={removed.name} views_failing={int((MISSING_TABLE['missing'] != '').sum())} check_failed={MISSING_FAILED}")

# %% [markdown]
# ## 6. Embeddings
#
# ### 6.1 Embedding Step
#
# The pooled feature vector of the hash-pinned ResNet-50 for every view of every arm, computed on the granted device in the torch environment. The step writes one ledger record per forward pass with the inputs' digests, the parameters and the output norms.

# %%
# run the embedding step in the torch environment and load its vectors
SAMPLER.set_phase("embeddings")
# a tie pixel shows whichever coincident surface this launch resolved, so every comparison with the golden view reads it as unchanged, the embedding included, the floor and every candidate alike
TIES = {key: regression.tie_mask(FRAMES[(golden_arm(key[0]), key[1])], frame, tie_depth_m=TIE_DEPTH_M, xp=xp) for key, frame in FRAMES.items() if key[0] != golden_arm(key[0]) and (golden_arm(key[0]), key[1]) in FRAMES}
UNTIED_DIR = RUN.dir("embeddings") / "untied"
UNTIED_DIR.mkdir(parents=True, exist_ok=True)


def embedding_input(key: tuple[str, str], frame: dict) -> Path:
    """The frame the embedding reads: golden as rendered, any other arm with its tie pixels taken from golden."""
    if key not in TIES:
        return frame["rgb_path"]
    untied = regression.untie(frame["rgb"], FRAMES[(golden_arm(key[0]), key[1])]["rgb"], TIES[key], xp=xp)
    path = UNTIED_DIR / f"{key[0]}__{key[1]}.npy"
    np.save(path, untied.get() if DEVICE else np.asarray(untied))
    return path


EMBED_MANIFEST = RUN.write_json(RUN.dir("embeddings") / "manifest.json", [{"key": f"{arm}::{view}", "path": str(embedding_input((arm, view), frame)), "untied": (arm, view) in TIES} for (arm, view), frame in FRAMES.items()], role="report")
print(f"[EMBED inputs] views={len(FRAMES)} untied={len(TIES)} tie_pixels={int(sum(int(m.sum()) for m in TIES.values()))} dir={UNTIED_DIR}")
EMBED_OUT = RUN.dir("embeddings") / "embeddings.npz"
EMBED_LEDGER = RUN.dir("embeddings") / "ledger.jsonl"
EMBED_LOG = RUN.dir("logs") / "embed_views.log"
argv = [str(EMBED_PYTHON), "-m", "programs.embed_views", "--manifest", str(EMBED_MANIFEST), "--weights", str(EMBED_WEIGHTS), "--weights-sha256", EMBED_WEIGHTS_SHA256, "--short-side", str(EMBED_SHORT_SIDE), "--batch", str(EMBED_BATCH), "--precision", EMBED_PRECISION, "--out", str(EMBED_OUT), "--ledger", str(EMBED_LEDGER)]
stage = report.start("EMBED", views=len(FRAMES), python=str(EMBED_PYTHON), weights=EMBED_WEIGHTS.name, short_side=EMBED_SHORT_SIDE)
started = time.perf_counter()
env = {**os.environ, "PYTHONPATH": str(TEAM_ROOT / "src"), "DT_SEED": str(run.PROJECT_SEED)}
with EMBED_LOG.open("w", encoding="utf-8") as log, subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) as process:
    for line in process.stdout:
        log.write(line)
        print(line.rstrip(), flush=True)
        if line.startswith("[EMBED batch]"):
            stage.step(batch=line.split()[2])
    returncode = process.wait()
if returncode != 0 or not EMBED_OUT.is_file():
    raise RuntimeError(f"the embedding step failed: returncode={returncode} log={EMBED_LOG}")
loaded_embeddings = np.load(EMBED_OUT)
EMBEDDINGS = {str(k): v for k, v in zip(loaded_embeddings["keys"], loaded_embeddings["embeddings"], strict=True)}
for path, role in ((EMBED_OUT, "table"), (EMBED_LEDGER, "report"), (EMBED_LOG, "log")):
    RUN.register(path, role=role)
LEDGER_RECORDS = [json.loads(line) for line in EMBED_LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]
stage.done("MEASURED", views=len(EMBEDDINGS), dims=int(loaded_embeddings["embeddings"].shape[1]), ledger_records=len(LEDGER_RECORDS), elapsed_s=round(time.perf_counter() - started, 1))

# %% [markdown]
# ## 7. Noise Floor & Thresholds
#
# ### 7.1 Floor Comparisons On The Device
#
# Structural similarity, mean absolute pixel difference, worst-tile difference and embedding distance of the repeat and the accumulated anchor against the golden views, on the granted device and checked once against the host implementation. The repeat feeds the floor; the anchor records convergence and the renderer's honoured sample count. No fixture arm is compared until the thresholds are on disk. The anchor's sidecars carry the renderer's accumulation limit read back after it was raised, so its effective sample count is measured rather than assumed.

# %%
# device metrics of the two floor comparisons against the golden views, the host cross-check and the anchor's effective sample count
SAMPLER.set_phase("metrics")
LUMA = {key: regression.luma(frame["rgb"], xp=xp) for key, frame in FRAMES.items()}

def compared_luma(arm: str, name: str):
    """The arm's luma against its preset's golden view, its tie pixels read as unchanged."""
    return regression.untie(LUMA[(arm, name)], LUMA[(golden_arm(arm), name)], TIES[(arm, name)], xp=xp)

def compared_rgb(arm: str, name: str):
    """The arm's colour against its preset's golden view, its tie pixels read as unchanged."""
    return regression.untie(FRAMES[(arm, name)]["rgb"], FRAMES[(golden_arm(arm), name)]["rgb"], TIES[(arm, name)], xp=xp)

def arm_metrics(arm: str) -> list[dict]:
    """Per-view metrics of one arm against its preset's golden set."""
    out, golden = [], golden_arm(arm)
    for view in arm_views(arm):
        name = view["name"]
        if (arm, name) not in FRAMES or (golden, name) not in FRAMES:
            continue
        luma = compared_luma(arm, name)
        out.append({"arm": arm, "preset": ARMS[arm]["preset"], "view": name, "ssim": regression.ssim(luma, LUMA[(golden, name)], gaussian=GAUSSIAN), "mapd": regression.mapd(compared_rgb(arm, name), FRAMES[(golden, name)]["rgb"], xp=xp), "tile_mad": regression.worst_tile_mad(luma, LUMA[(golden, name)], tile=TILE_PX, xp=xp), "embedding_rmse": regression.embedding_rmse(EMBEDDINGS[f"{arm}::{name}"], EMBEDDINGS[f"{golden}::{name}"], xp=xp), "tie_pixels": int(TIES[(arm, name)].sum())})
    return out

first = GOLDEN_VIEWS[0]["name"]
host_a, host_b = (np.asarray(renders.load_view(RESULTS[a].out_dir, first)["arrays"]["rgb"]) for a in ("anchor", "golden"))
CROSS_CHECK = {"view": first, "device_ssim": regression.ssim(LUMA[("anchor", first)], LUMA[("golden", first)], gaussian=GAUSSIAN), "host_ssim": imagecompare.ssim(host_a, host_b), "device_mapd": regression.mapd(FRAMES[("anchor", first)]["rgb"], FRAMES[("golden", first)]["rgb"], xp=xp), "host_mapd": regression.mapd(host_a, host_b)}
FLOOR_COMPARISONS = ["repeat", "anchor"]
ANCHOR_SPP = TOTAL_SPP * ANCHOR_FACTOR
stage = report.start("FLOOR METRICS", arms=len(FLOOR_COMPARISONS), views=len(GOLDEN_VIEWS), device=DEVICE, anchor_spp=ANCHOR_SPP)
METRIC_ROWS = []
for arm in report.track(stage, FLOOR_COMPARISONS, total=len(FLOOR_COMPARISONS)):
    METRIC_ROWS.extend(arm_metrics(arm))
FLOOR_METRICS = pd.DataFrame(METRIC_ROWS)
ANCHOR_ACCUMULATION = pd.DataFrame([{"view": v["name"], **{k: json.loads((RESULTS["anchor"].out_dir / f"{v['name']}.sidecar.json").read_text(encoding="utf-8"))["accumulation"][k] for k in ("requested_spp", "per_iteration_spp", "total_spp_limit", "clamp_spp_limit", "effective_spp")}} for v in GOLDEN_VIEWS])
ANCHOR_EFFECTIVE_SPP = int(ANCHOR_ACCUMULATION["effective_spp"].min())
anchor_rows, repeat_rows_floor = FLOOR_METRICS[FLOOR_METRICS["arm"] == "anchor"], FLOOR_METRICS[FLOOR_METRICS["arm"] == "repeat"]
ANCHOR_MOVES = bool(len(anchor_rows)) and bool((anchor_rows["mapd"] > 0.0).all())
display(FLOOR_METRICS.groupby("arm", as_index=False).agg(views=("view", "count"), min_ssim=("ssim", "min"), max_mapd=("mapd", "max"), median_mapd=("mapd", "median"), max_tile_mad=("tile_mad", "max"), max_embedding_rmse=("embedding_rmse", "max")))
display(ANCHOR_ACCUMULATION)
stage.done("MEASURED", rows=len(FLOOR_METRICS), anchor_effective_spp=ANCHOR_EFFECTIVE_SPP, anchor_moves=ANCHOR_MOVES)
print(f"[FLOOR METRICS] rows={len(FLOOR_METRICS)} anchor_effective_spp={ANCHOR_EFFECTIVE_SPP}/{ANCHOR_SPP} anchor_moves={ANCHOR_MOVES} median_mapd anchor={float(anchor_rows['mapd'].median()):.3e} repeat={float(repeat_rows_floor['mapd'].median()):.3e} cross_check={ {k: (round(v, 8) if isinstance(v, float) else v) for k, v in CROSS_CHECK.items()} }")

# %% [markdown]
# ### 7.2 Floor Comparison & Thresholds
#
# Each preset's floor is its own repeat, a second launch of the identical configuration, and, when REGRESSION_FLOOR_RUNS names earlier sealed runs of the same release, their renders of the unchanged release (a golden set, or a release gate's regression arm) as repeats captured in another job, each view taking its worst over all of them; renders inside one job can match bit for bit while another job's differ. Where that repeat reproduces at least half of its golden views bit for bit, the thresholds, which hold every view at or above the median view's floor, would freeze at zero, and a later launch that differs by the harness's launch-to-launch residual would read as a regression. That residual comes and goes with the load on the card, so such a preset takes the pooled repeat floor: the worst residual of every preset's repeat in this run, the same harness on the same cameras, held for every view of the preset. When no repeat in the run differs from its golden set at all, the run stops, because no residual was measured to set a floor from. The anchor at four times the samples measures convergence, not launch-to-launch change, and sets no floor. The thresholds sit at the detection ratio over each view's floor and are written to disk here, before any fixture comparison is computed.

# %%
# measure every preset's repeat, pool their residuals per view, and freeze the fixture preset's thresholds
SAMPLER.set_phase("thresholds")
METRIC_KEYS = ("ssim", "mapd", "tile_mad", "embedding_rmse")
other_presets = [preset for preset in ALL_PRESETS if preset != GOLDEN_PRESET]
REPEAT_ROWS = {GOLDEN_PRESET: FLOOR_METRICS[FLOOR_METRICS["arm"] == "repeat"].to_dict(orient="records")}
for preset in other_presets:
    REPEAT_ROWS[preset] = arm_metrics(f"repeat__{preset}")
    if not REPEAT_ROWS[preset]:
        raise RuntimeError(f"preset {preset!r} has no loaded repeat views to set its floor from")
    METRIC_ROWS.extend(REPEAT_ROWS[preset])
FLOOR_ARM_OF = {preset: "repeat" if preset == GOLDEN_PRESET else f"repeat__{preset}" for preset in ALL_PRESETS}
XJOB_ROWS = {preset: [] for preset in ALL_PRESETS}
for arm, spec in ARMS.items():
    if "external" in spec:
        rows = arm_metrics(arm)
        if not rows:
            raise RuntimeError(f"floor arm {arm} loaded no views from {spec['external']}")
        XJOB_ROWS[spec["preset"]].extend(rows)
        METRIC_ROWS.extend(rows)


def worst_per_view(rows: list[dict], arm: str, preset: str) -> list[dict]:
    """Each view's worst comparison over the given repeats."""
    out = {}
    for row in rows:
        worst = out.setdefault(row["view"], {"arm": arm, "preset": preset, "view": row["view"], "ssim": 1.0, "mapd": 0.0, "tile_mad": 0.0, "embedding_rmse": 0.0, "tie_pixels": 0})
        worst["ssim"] = min(worst["ssim"], row["ssim"])
        for key in ("mapd", "tile_mad", "embedding_rmse", "tie_pixels"):
            worst[key] = max(worst[key], row[key])
    return list(out.values())


OWN_SOURCE = "repeat_and_cross_job" if FLOOR_RUNS else "repeat"
FLOOR_ROWS = {preset: worst_per_view(REPEAT_ROWS[preset] + XJOB_ROWS[preset], OWN_SOURCE, preset) if FLOOR_RUNS else REPEAT_ROWS[preset] for preset in ALL_PRESETS}
for preset in ALL_PRESETS:
    if XJOB_ROWS[preset]:
        print(f"[FLOOR cross job] preset={preset} rows={len(XJOB_ROWS[preset])} max_mapd={max(r['mapd'] for r in XJOB_ROWS[preset]):.3e} max_tile_mad={max(r['tile_mad'] for r in XJOB_ROWS[preset]):.3e} repeat_max_mapd={max(r['mapd'] for r in REPEAT_ROWS[preset]):.3e}")


def identical(row: dict) -> bool:
    """A comparison that reproduced the golden view bit for bit on every metric."""
    return row["mapd"] == 0.0 and row["tile_mad"] == 0.0 and row["embedding_rmse"] == 0.0 and row["ssim"] >= 1.0


POOLED = {}
for row in (r for rows in FLOOR_ROWS.values() for r in rows):
    worst = POOLED.setdefault(row["view"], {"ssim": 1.0, "mapd": 0.0, "tile_mad": 0.0, "embedding_rmse": 0.0, "tie_pixels": 0, "from": []})
    worst["ssim"] = min(worst["ssim"], row["ssim"])
    for key in ("mapd", "tile_mad", "embedding_rmse", "tie_pixels"):
        worst[key] = max(worst[key], row[key])
    worst["from"].append(row["preset"])


def floor_rule(preset: str) -> tuple[str, list[dict], float, str]:
    """The floor and scope a preset's thresholds freeze from: its own repeat per view, or the pooled repeat floor's worst view when its repeat reproduces half its views bit for bit."""
    own = FLOOR_ROWS[preset]
    share = float(np.mean([identical(r) for r in own]))
    if share < 0.5:
        return OWN_SOURCE, own, share, THRESHOLD_SCOPE
    pooled = [{"arm": "pooled_repeat", "preset": preset, "view": r["view"], **{k: POOLED[r["view"]][k] for k in (*METRIC_KEYS, "tie_pixels")}, "pooled_from": ",".join(sorted(set(POOLED[r["view"]]["from"])))} for r in own]
    if all(identical(r) for r in pooled):
        raise RuntimeError(f"preset {preset!r}: every repeat of every preset reproduced its golden views bit for bit at {preset!r}'s cameras; no launch-to-launch residual was measured to set its thresholds from")
    return "pooled_repeat", pooled, share, "worst"


# label noise per view: each class's largest share move over the same floor comparisons, recorded with the thresholds so the gate judges a class-share move against it
SHARES = {key: regression.class_shares(frame["semantic"], frame["semantic_labels"], xp=xp) for key, frame in FRAMES.items()}
FLOOR_LABEL_ARMS = {preset: [FLOOR_ARM_OF[preset], *[arm for arm, spec in ARMS.items() if "external" in spec and spec["preset"] == preset]] for preset in ALL_PRESETS}
SHARE_NOISE = {}
noise_stage = report.start("LABEL NOISE", presets=len(ALL_PRESETS), floor_arms=sum(len(arms) for arms in FLOOR_LABEL_ARMS.values()))
for preset in report.track(noise_stage, ALL_PRESETS, total=len(ALL_PRESETS)):
    SHARE_NOISE[preset] = {view["name"]: regression.share_noise(SHARES[(golden_arm(FLOOR_ARM_OF[preset]), view["name"])], [SHARES[(arm, view["name"])] for arm in FLOOR_LABEL_ARMS[preset]]) for view in PRESET_VIEWS[preset]}
    moved = {view: max(noise.values(), default=0.0) for view, noise in SHARE_NOISE[preset].items()}
    noise_stage.step(preset=preset, views_with_share_move=sum(v > 0.0 for v in moved.values()), max_share_move=max(moved.values()))
    print(f"[LABEL NOISE] preset={preset} floor_arms={','.join(FLOOR_LABEL_ARMS[preset])} views_with_share_move={sum(v > 0.0 for v in moved.values())}/{len(moved)} max_share_move={max(moved.values()):.3e}")
noise_stage.done("MEASURED", presets=len(SHARE_NOISE))

REPEAT_IDENTICAL_SHARE = float(np.mean([identical(r) for r in REPEAT_ROWS[GOLDEN_PRESET]]))
REPEAT_IDENTICAL = REPEAT_IDENTICAL_SHARE == 1.0
FLOOR_ARM = "repeat"
FLOOR_SOURCE, floor_rows, _, FLOOR_SCOPE = floor_rule(GOLDEN_PRESET)
THRESHOLDS = regression.thresholds_from_floor(floor_rows, detect_ratio=DETECT_RATIO, basis=f"{FLOOR_SOURCE}_vs_golden", scope=FLOOR_SCOPE)
THRESHOLDS.update({"run_id": RUN.run_id, "attempt": ATTEMPT["attempt_id"], "floor_arm": FLOOR_SOURCE, "repeat_identical": REPEAT_IDENTICAL, "repeat_identical_share": REPEAT_IDENTICAL_SHARE, "spp": TOTAL_SPP, "anchor_spp": ANCHOR_SPP, "anchor_spp_effective": ANCHOR_EFFECTIVE_SPP, "preset": GOLDEN_PRESET, "share_noise": SHARE_NOISE[GOLDEN_PRESET], "tile_px": TILE_PX, "embedding": {"model": "resnet50", "weights_sha256": EMBED_WEIGHTS_SHA256, "short_side": EMBED_SHORT_SIDE}, "per_view_floor": floor_rows})
THRESHOLDS_PATH = RUN.write_json(RUN.dir("reports") / "regression_thresholds.json", THRESHOLDS, role="report")
THRESHOLDS_WRITTEN_AT = THRESHOLDS_PATH.stat().st_mtime
display(pd.DataFrame([{"view": view, "pooled_from": ",".join(sorted(set(w["from"]))), **{k: w[k] for k in METRIC_KEYS}} for view, w in POOLED.items()]))
display(pd.DataFrame([{"metric": m, "floor": THRESHOLDS["floors"][m], "worst_view": THRESHOLDS["worst_views"][m], "threshold": THRESHOLDS[{"ssim": "ssim_floor", "mapd": "mapd_ceiling", "tile_mad": "tile_mad_ceiling", "embedding_rmse": "embedding_rmse_ceiling"}[m]]} for m in regression.METRICS]))
if "per_view" in THRESHOLDS:
    display(pd.DataFrame([{"view": view, **limits["floors"], **{k: v for k, v in limits.items() if k != "floors"}} for view, limits in THRESHOLDS["per_view"].items()]))
print(f"[THRESHOLDS] scope={THRESHOLDS['scope']} floor={FLOOR_SOURCE} repeat_identical_share={REPEAT_IDENTICAL_SHARE:.2f} ssim_floor={THRESHOLDS['ssim_floor']:.6f} mapd_ceiling={THRESHOLDS['mapd_ceiling']:.6f} tile_mad_ceiling={THRESHOLDS['tile_mad_ceiling']:.6f} tile_px={TILE_PX} embedding_rmse_ceiling={THRESHOLDS['embedding_rmse_ceiling']:.6f} path={THRESHOLDS_PATH}")

# %% [markdown]
# ### 7.3 Per-Preset Thresholds
#
# Every other preset the release ships is judged against its own golden set, with thresholds frozen by the same floor rule at the same detection ratio and scope, also written before any fixture is compared.

# %%
# derive and write each preset's thresholds by the floor rule
SAMPLER.set_phase("preset_thresholds")
PRESET_THRESHOLDS = {GOLDEN_PRESET: THRESHOLDS}
PRESET_FLOOR_SOURCES = {GOLDEN_PRESET: FLOOR_SOURCE}
PRESET_THRESHOLD_PATHS = {GOLDEN_PRESET: RUN.write_json(RUN.dir("reports") / f"regression_thresholds_{GOLDEN_PRESET}.json", THRESHOLDS, role="report")}
preset_rows = [{"preset": GOLDEN_PRESET, "floor": FLOOR_SOURCE, "repeat_identical_share": REPEAT_IDENTICAL_SHARE, "views": len(floor_rows), **{k: THRESHOLDS[k] for k in ("ssim_floor", "mapd_ceiling", "tile_mad_ceiling", "embedding_rmse_ceiling")}, "path": PRESET_THRESHOLD_PATHS[GOLDEN_PRESET].name}]
stage = report.start("PRESET THRESHOLDS", presets=len(other_presets), detect_ratio=DETECT_RATIO, scope=THRESHOLD_SCOPE)
for preset in report.track(stage, other_presets, total=len(other_presets)):
    source, rows, identical_share, scope = floor_rule(preset)
    PRESET_FLOOR_SOURCES[preset] = source
    limits = regression.thresholds_from_floor(rows, detect_ratio=DETECT_RATIO, basis=f"{source}_vs_golden__{preset}", scope=scope)
    limits.update({"run_id": RUN.run_id, "attempt": ATTEMPT["attempt_id"], "floor_arm": source, "repeat_identical": identical_share == 1.0, "repeat_identical_share": identical_share, "spp": TOTAL_SPP, "preset": preset, "share_noise": SHARE_NOISE[preset], "tile_px": TILE_PX, "embedding": {"model": "resnet50", "weights_sha256": EMBED_WEIGHTS_SHA256, "short_side": EMBED_SHORT_SIDE}, "per_view_floor": rows})
    PRESET_THRESHOLDS[preset] = limits
    PRESET_THRESHOLD_PATHS[preset] = RUN.write_json(RUN.dir("reports") / f"regression_thresholds_{preset}.json", limits, role="report")
    preset_rows.append({"preset": preset, "floor": source, "repeat_identical_share": identical_share, "views": len(rows), **{k: limits[k] for k in ("ssim_floor", "mapd_ceiling", "tile_mad_ceiling", "embedding_rmse_ceiling")}, "path": PRESET_THRESHOLD_PATHS[preset].name})
    stage.step(preset=preset, floor=source, mapd_ceiling=limits["mapd_ceiling"], ssim_floor=limits["ssim_floor"])
PRESET_THRESHOLDS_WRITTEN_AT = max(path.stat().st_mtime for path in PRESET_THRESHOLD_PATHS.values())
PRESET_THRESHOLD_TABLE = pd.DataFrame(preset_rows)
display(PRESET_THRESHOLD_TABLE)
stage.done("MEASURED", presets=len(PRESET_THRESHOLDS), written_at=round(PRESET_THRESHOLDS_WRITTEN_AT, 3))
print(f"[PRESET THRESHOLDS] {' '.join(f'{r.preset}:{r.floor}:mapd<={r.mapd_ceiling:.3e},ssim>={r.ssim_floor:.6f}' for r in PRESET_THRESHOLD_TABLE.itertuples())} written_at={PRESET_THRESHOLDS_WRITTEN_AT:.3f}")

# %% [markdown]
# ### 7.4 Fixture Comparisons
#
# The sun, material, geometry and label fixtures against the golden views, computed only now that the thresholds are on disk; the start time is recorded so the order is checked, not asserted.

# %%
# compare every fixture arm against the golden views after the thresholds were written
SAMPLER.set_phase("fixture_metrics")
FIXTURE_ARMS = [arm for arm in ARMS if arm not in ("golden", *FLOOR_COMPARISONS) and ARMS[arm]["preset"] == GOLDEN_PRESET and "external" not in ARMS[arm]]
FIXTURE_METRICS_STARTED_AT = time.time()
stage = report.start("FIXTURE METRICS", arms=len(FIXTURE_ARMS), views=len(GOLDEN_VIEWS), device=DEVICE)
for arm in report.track(stage, FIXTURE_ARMS, total=len(FIXTURE_ARMS)):
    METRIC_ROWS.extend(arm_metrics(arm))
METRICS = pd.DataFrame(METRIC_ROWS)
display(METRICS[METRICS["arm"].isin(FIXTURE_ARMS)].groupby("arm", as_index=False).agg(views=("view", "count"), min_ssim=("ssim", "min"), max_mapd=("mapd", "max"), max_tile_mad=("tile_mad", "max"), max_embedding_rmse=("embedding_rmse", "max")))
stage.done("MEASURED", rows=len(METRICS), order_ok=THRESHOLDS_WRITTEN_AT <= FIXTURE_METRICS_STARTED_AT)
print(f"[FIXTURE METRICS] arms={','.join(FIXTURE_ARMS)} rows={len(METRICS)} thresholds_written_at={THRESHOLDS_WRITTEN_AT:.3f} fixture_metrics_started_at={FIXTURE_METRICS_STARTED_AT:.3f} order_ok={THRESHOLDS_WRITTEN_AT <= FIXTURE_METRICS_STARTED_AT}")

# %% [markdown]
# ## 8. Evaluation
#
# ### 8.1 Breaches Per Arm
#
# Every arm against its preset's thresholds. Every repeat must pass everywhere; the sun, material and geometry fixtures must each breach on at least one view.

# %%
# apply the thresholds to every arm
SAMPLER.set_phase("evaluation")
METRICS["breaches"] = [",".join(regression.breaches(row, PRESET_THRESHOLDS[ARMS[row["arm"]]["preset"]])) for row in METRICS.to_dict(orient="records")]
METRICS["flagged"] = METRICS["breaches"] != ""
ARM_VERDICTS = METRICS.groupby("arm", as_index=False).agg(views=("view", "count"), flagged_views=("flagged", "sum"), min_ssim=("ssim", "min"), max_mapd=("mapd", "max"), max_tile_mad=("tile_mad", "max"), max_embedding_rmse=("embedding_rmse", "max"))
ARM_VERDICTS["flagged"] = ARM_VERDICTS["flagged_views"] > 0
ARM_VERDICTS["annotated"] = ARM_VERDICTS["arm"].isin(list(EXPECTED))
display(ARM_VERDICTS)
METRICS_PATH = RUN.write_text(RUN.dir("reports") / "view_metrics.csv", METRICS.to_csv(index=False), role="table")
print(f"[BREACHES] {' '.join(f'{r.arm}={int(r.flagged_views)}/{int(r.views)}' for r in ARM_VERDICTS.itertuples())} table={METRICS_PATH.name}")

# %% [markdown]
# ### 8.2 Metric Distributions Against The Thresholds
#
# Each panel shows one metric for every view of every arm with the threshold drawn across it.

# %%
# plot every metric per arm against its threshold
stage = report.start("METRICS FIGURE", arms=len([a for a in ARMS if a != "golden" and ARMS[a]["preset"] == GOLDEN_PRESET]), metrics=len(regression.METRICS))
fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
arms_order = [a for a in ARMS if a != "golden" and ARMS[a]["preset"] == GOLDEN_PRESET]
for ax, metric, threshold, label in ((axes[0], "ssim", THRESHOLDS["ssim_floor"], "1 - structural similarity"), (axes[1], "mapd", THRESHOLDS["mapd_ceiling"], "mean absolute pixel difference"), (axes[2], "tile_mad", THRESHOLDS["tile_mad_ceiling"], f"worst {TILE_PX} px tile luma difference"), (axes[3], "embedding_rmse", THRESHOLDS["embedding_rmse_ceiling"], "embedding RMSE")):
    for index, arm in enumerate(arms_order):
        values = METRICS.loc[METRICS["arm"] == arm, metric].to_numpy()
        values = 1.0 - values if metric == "ssim" else values
        ax.scatter(np.full(len(values), index), np.maximum(values, 1e-9), s=22, color=figures.ACCENT if arm in ("repeat", "anchor") else "#d9534f")
    ax.axhline(1.0 - threshold if metric == "ssim" else threshold, color="#3a3a3a", linestyle="--", label="worst-view threshold")
    if "per_view" in THRESHOLDS:
        key = {"ssim": "ssim_floor", "mapd": "mapd_ceiling", "tile_mad": "tile_mad_ceiling", "embedding_rmse": "embedding_rmse_ceiling"}[metric]
        per_view = [1.0 - v[key] if metric == "ssim" else v[key] for v in THRESHOLDS["per_view"].values()]
        ax.axhspan(min(per_view), max(per_view), color="#3a3a3a", alpha=0.15, label="per-view thresholds")
    ax.set_yscale("log")
    ax.set_xticks(range(len(arms_order)))
    ax.set_xticklabels(arms_order, rotation=25, fontsize=8)
    ax.set_title(label)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
fig.tight_layout()
FIGURE_METRICS = figures.publish(fig, RUN.dir("figures") / "metrics_vs_thresholds.png", subject="structural dissimilarity, pixel difference and embedding distance per view and arm against the derived thresholds", sidecar={"thresholds": {k: THRESHOLDS[k] for k in ("ssim_floor", "mapd_ceiling", "tile_mad_ceiling", "embedding_rmse_ceiling")}, "scope": THRESHOLDS["scope"], "per_view": THRESHOLDS.get("per_view"), "arms": ARM_VERDICTS.to_dict(orient="records")})
stage.done("MEASURED", figure=FIGURE_METRICS.name)
print(f"[FIGURE metrics] path={FIGURE_METRICS}")

# %% [markdown]
# ### 8.3 Label Check & Verdict
#
# Class pixel shares of every arm against the golden views, and the pixels whose instance prim is the same in both frames while its class differs. A share moves when it changes by the detection ratio over the floor comparison's move, or at all where the floor comparison does not move it. A relabelled pixel is semantic drift on any arm, annotated or not. A pixel that shows another prim of the same class at unchanged depth is a tie between coincident surfaces, whose owner the renderer settles per launch: it is counted on every arm, the repeat arm's count is the instance floor, and it never counts as moved geometry. A share that moves with no relabel is geometry revealing or hiding a neighbour: it is an accepted change only on an annotated arm whose moved instances, ties excluded, concentrate in the annotated region at the detection ratio, and a regression everywhere else.

# %%
# class shares, relabelled pixels and the label verdict of every arm on the device
def region_mask(arm: str, name: str):
    """The annotated region of one arm in one view, the union of the golden and the arm's own labels."""
    spec = EXPECTED[arm]["region"]
    mask = xp.zeros(LUMA[("golden", name)].shape, dtype=bool)
    for key in (("golden", name), (arm, name)):
        frame = FRAMES[key]
        if spec.get("classes"):
            mask |= regression.class_mask(frame["semantic"], frame["semantic_labels"], spec["classes"], xp=xp)
        if spec.get("prims"):
            mask |= regression.prim_mask(frame["instance"], frame["instance_labels"], spec["prims"], xp=xp)
    return mask

label_rows = []
label_arms = [a for a in ARMS if a != golden_arm(a)]
stage = report.start("LABELS", arms=len(label_arms), floor_arm=FLOOR_ARM, detect_ratio=DETECT_RATIO, relabel_min_pixels=RELABEL_MIN_PIXELS, tie_depth_m=TIE_DEPTH_M)
for arm in report.track(stage, label_arms, total=len(label_arms)):
    annotated = arm in EXPECTED
    golden = golden_arm(arm)
    # another preset's repeat is its own floor, as the fixture preset's repeat is when it sets the floor
    floor = FLOOR_ARM if ARMS[arm]["preset"] == GOLDEN_PRESET else arm
    for view in arm_views(arm):
        name = view["name"]
        drift = regression.share_drift(SHARES[(arm, name)], SHARES[(golden, name)], SHARES[(floor, name)], detect_ratio=DETECT_RATIO, noise_move=SHARE_NOISE[ARMS[arm]["preset"]][name])
        relabel = regression.relabelled_pixels(FRAMES[(golden, name)], FRAMES[(arm, name)], xp=xp)
        ties = regression.instance_ties(FRAMES[(golden, name)], FRAMES[(arm, name)], tie_depth_m=TIE_DEPTH_M, xp=xp)
        moved = regression.moved_instance_region(FRAMES[(golden, name)], FRAMES[(arm, name)], region_mask(arm, name), tie_depth_m=TIE_DEPTH_M, xp=xp) if annotated and drift else None
        verdict = regression.label_verdict(drifted=bool(drift), relabelled=relabel["relabelled_pixels"], annotated=annotated, enrichment=moved["enrichment"] if moved else None, detect_ratio=DETECT_RATIO, relabel_min_pixels=RELABEL_MIN_PIXELS)
        label_rows.append({"arm": arm, "view": name, "drifted_classes": ",".join(d["class"] for d in drift), "drift": bool(drift), "relabelled_pixels": relabel["relabelled_pixels"], "transitions": ";".join(f"{k}:{v}" for k, v in relabel["transitions"].items()), "swapped_pixels": ties["swapped_pixels"], "tie_pixels": ties["tie_pixels"], "tie_pairs": ";".join(f"{k}:{v}" for k, v in ties["tie_pairs"].items()), "moved_pixels": moved["moved_pixels"] if moved else None, "moved_enrichment": moved["enrichment"] if moved else None, "verdict": verdict})
LABELS = pd.DataFrame(label_rows)
LABEL_VERDICTS = LABELS.groupby("arm", as_index=False).agg(views=("view", "count"), drifted_views=("drift", "sum"), relabelled_views=("relabelled_pixels", lambda v: int((v > RELABEL_MIN_PIXELS).sum())), semantic_drift_views=("verdict", lambda v: int((v == "semantic_drift").sum())), accepted_geometry_views=("verdict", lambda v: int((v == "accepted_geometry").sum())), regression_views=("verdict", lambda v: int((v == "regression").sum())), tie_views=("tie_pixels", lambda v: int((v > 0).sum())), tie_pixels=("tie_pixels", "sum"), untied_swaps=("swapped_pixels", "sum"))
LABEL_VERDICTS["untied_swaps"] = LABEL_VERDICTS["untied_swaps"] - LABEL_VERDICTS["tie_pixels"]
display(LABEL_VERDICTS)
display(LABELS[LABELS["verdict"] != "unchanged"].head(16))
LABELS_PATH = RUN.write_text(RUN.dir("reports") / "label_check.csv", LABELS.to_csv(index=False), role="table")
stage.done("MEASURED", rows=len(LABELS), drifted=int(LABELS["drift"].sum()), semantic_drift=int((LABELS["verdict"] == "semantic_drift").sum()), table=LABELS_PATH.name)
print(f"[LABELS] {' '.join(f'{r.arm}=drift:{int(r.drifted_views)},relabel:{int(r.relabelled_views)},semantic:{int(r.semantic_drift_views)},geometry:{int(r.accepted_geometry_views)},regression:{int(r.regression_views)},ties:{int(r.tie_pixels)}px/{int(r.tie_views)}v/{int(r.views)}' for r in LABEL_VERDICTS.itertuples())} table={LABELS_PATH.name}")
for pair, count in LABELS[LABELS["arm"] == FLOOR_ARM]["tie_pairs"].str.split(";").explode().dropna().loc[lambda v: v != ""].str.rsplit(":", n=1).map(tuple).value_counts().head(4).items():
    print(f"[LABELS instance floor] {FLOOR_ARM} tie pair {pair[0]} pixels={pair[1]} views={count}")

# %% [markdown]
# ### 8.4 Change Regions Of Annotated Arms
#
# For every view an annotated arm breaches, the changed pixels are located against the local noise of the floor comparison, and their share inside the annotated region is compared with the region's share of the frame. The changed pixels that land outside the region are counted and named by class; that count is reported, not gated, because a material change legitimately reaches reflections. A breach whose changed pixels number fewer than one tile is judged at the worst-tile metric's own resolution: the tiles over the view's ceiling must concentrate in the tiles the region touches at the detection ratio. Enrichment cannot exceed one over the region's share of the frame, so where the region fills more than one detection ratio's worth of the frame the change is also localized when the share of changed pixels outside it falls below the frame's outside share by the detection ratio. A breach judged by its pixels needs a region that can hold one tile of them to count as in frame. A breached view in which the annotated region is out of frame has no enrichment to score; it is kept in the table with the classes its change reached, which is the reflection the change travelled through.

# %%
# locate the changed pixels of every breached view of an annotated arm, and name the classes of those outside its region
region_rows = []
breached_annotated = METRICS[METRICS["flagged"] & METRICS["arm"].isin(list(EXPECTED))].to_dict(orient="records")
stage = report.start("REGIONS", breached_annotated_views=len(breached_annotated), sigma_px=REGION_SIGMA_PX)
for row in report.track(stage, breached_annotated, total=len(breached_annotated)):
    arm, name = row["arm"], row["view"]
    delta, noise, mask = compared_luma(arm, name) - LUMA[("golden", name)], compared_luma(FLOOR_ARM, name) - LUMA[("golden", name)], region_mask(arm, name)
    located = regression.change_region(delta, noise, mask, detect_ratio=DETECT_RATIO, quantum=QUANTUM, gaussian=GAUSSIAN, sigma=REGION_SIGMA_PX, xp=xp)
    changed = regression.change_mask(delta, noise, detect_ratio=DETECT_RATIO, quantum=QUANTUM, gaussian=GAUSSIAN, sigma=REGION_SIGMA_PX, xp=xp)
    outside = regression.outside_classes(changed, mask, FRAMES[("golden", name)]["semantic"], FRAMES[("golden", name)]["semantic_labels"], xp=xp)
    tiles = regression.tile_localization(delta, mask, tile=TILE_PX, ceiling=THRESHOLDS.get("per_view", {}).get(name, THRESHOLDS)["tile_mad_ceiling"], xp=xp)
    judged = regression.judged_localization(located, tiles, tile=TILE_PX, detect_ratio=DETECT_RATIO)
    region_rows.append({"arm": arm, "view": name, "reason": EXPECTED[arm]["reason"], **located, **tiles, **judged, "changed_outside": located["changed_pixels"] - located["changed_inside"], "outside_classes": ";".join(f"{r['class']}:{r['pixels']}" for r in outside)})
REGIONS = pd.DataFrame(region_rows, columns=["arm", "view", "reason", "changed_pixels", "changed_inside", "inside_share", "region_share", "region_pixels", "enrichment", "hot_tiles", "hot_tiles_inside", "region_tile_share", "tile_enrichment", "resolution", "judged_enrichment", "judged_depletion", "region_visible", "localized", "changed_outside", "outside_classes"])
display(REGIONS)
REGIONS_PATH = RUN.write_text(RUN.dir("reports") / "change_regions.csv", REGIONS.to_csv(index=False), role="table")
stage.done("MEASURED", rows=len(REGIONS), table=REGIONS_PATH.name)
print(f"[REGIONS] breached_annotated_views={len(REGIONS)} region_in_frame={int(REGIONS['region_visible'].sum()) if len(REGIONS) else 0} localized={int(REGIONS['localized'].sum()) if len(REGIONS) else 0} table={REGIONS_PATH.name}")

# %% [markdown]
# ### 8.5 Golden, Fixture & Difference Montage
#
# For each image-changing fixture, the view it moved most: the golden frame, the fixture frame and their absolute luma difference.

# %%
# montage of the most-changed view of each image fixture
fixtures_shown = [a for a in ("sun", "gold_roughness", "segment_tilt") if a in ARMS]
fig, axes = plt.subplots(len(fixtures_shown), 3, figsize=(15, 3.1 * len(fixtures_shown)), squeeze=False)
montage_rows = []
stage = report.start("MONTAGE", fixtures=len(fixtures_shown))
for row_index, arm in report.track(stage, list(enumerate(fixtures_shown)), total=len(fixtures_shown)):
    worst = METRICS[METRICS["arm"] == arm].sort_values("mapd", ascending=False).iloc[0]
    name = worst["view"]
    golden_rgb = np.asarray(FRAMES[("golden", name)]["rgb"].get() if DEVICE else FRAMES[("golden", name)]["rgb"])[..., :3]
    fixture_rgb = np.asarray(FRAMES[(arm, name)]["rgb"].get() if DEVICE else FRAMES[(arm, name)]["rgb"])[..., :3]
    diff = np.abs(imagecompare.luma(fixture_rgb) - imagecompare.luma(golden_rgb))
    montage_rows.append({"arm": arm, "view": name, "mapd": float(worst["mapd"]), "ssim": float(worst["ssim"]), "max_luma_diff": float(diff.max())})
    for col, (image, title) in enumerate(((golden_rgb, f"golden {name}"), (fixture_rgb, arm), (diff, f"|luma diff| max {diff.max():.3f}"))):
        axes[row_index][col].imshow(image, cmap="magma" if col == 2 else None)
        axes[row_index][col].set_title(title, fontsize=8)
        axes[row_index][col].axis("off")
fig.tight_layout()
FIGURE_MONTAGE = figures.publish(fig, RUN.dir("figures") / "fixture_montage.png", subject="golden frame, fixture frame and absolute luma difference for the view each image fixture moved most", sidecar={"views": montage_rows})
stage.done("MEASURED", figure=FIGURE_MONTAGE.name)
print(f"[FIGURE montage] path={FIGURE_MONTAGE} views={[r['view'] for r in montage_rows]}")

# %% [markdown]
# ### 8.6 Cost
#
# Wall-clock per arm from the capture results, so the per-release cost of the golden set is on record.

# %%
# capture cost per arm
COST = pd.DataFrame([{"arm": arm, "views": res.report.get("views", 0), "spp": ARMS[arm]["spp"], "elapsed_s": round(res.elapsed_s, 1), "status": res.status} for arm, res in RESULTS.items()])
COST["s_per_view"] = COST["elapsed_s"] / COST["views"].clip(lower=1)
display(COST)
COST_PATH = RUN.write_text(RUN.dir("reports") / "cost.csv", COST.to_csv(index=False), role="table")
print(f"[COST] golden_set_s={float(COST.loc[COST['arm'] == 'golden', 'elapsed_s'].iloc[0]):.1f} total_s={COST['elapsed_s'].sum():.1f} table={COST_PATH.name}")

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance Sheet
#
# The protocol's acceptance criteria, each decided by a measurement above.

# %%
# record every acceptance criterion against its measurement
verdict = ARM_VERDICTS.set_index("arm")
labels_by_arm = LABEL_VERDICTS.set_index("arm")
rendered_incomplete = int((INVENTORY["missing"] != "").sum())
THRESHOLDS_BEFORE = THRESHOLDS_WRITTEN_AT <= FIXTURE_METRICS_STARTED_AT
image_fixtures = ["sun", "gold_roughness", "segment_tilt"]
annotated_breached = REGIONS["arm"].unique().tolist() if len(REGIONS) else []
ACCEPT.record("RG-01", "Every golden, repeat, anchor and fixture view renders with the published pose and lens and carries its sidecar and every requested buffer", passed=rendered_incomplete == 0 and not camera_drift, measured=f"views={len(INVENTORY)} incomplete={rendered_incomplete} camera_drift={len(camera_drift)}", evidence=str(INVENTORY_PATH))
ACCEPT.record("RG-02", "The unchanged repetition passes every threshold on every view, moves no class share and relabels no pixel", passed=int(verdict.loc["repeat", "flagged_views"]) == 0 and int(labels_by_arm.loc["repeat", "drifted_views"]) == 0 and int(labels_by_arm.loc["repeat", "relabelled_views"]) == 0, measured=f"flagged_views={int(verdict.loc['repeat', 'flagged_views'])} drifted_views={int(labels_by_arm.loc['repeat', 'drifted_views'])} relabelled_views={int(labels_by_arm.loc['repeat', 'relabelled_views'])} bit_identical={REPEAT_IDENTICAL} instance_ties={int(labels_by_arm.loc['repeat', 'tie_pixels'])}px/{int(labels_by_arm.loc['repeat', 'tie_views'])}views untied_swaps={int(labels_by_arm.loc['repeat', 'untied_swaps'])}", evidence=str(METRICS_PATH))
ACCEPT.record("RG-03", "The thresholds are derived from the floor comparison and written before any fixture comparison is computed", passed=THRESHOLDS_BEFORE and THRESHOLDS["basis"] == f"{FLOOR_SOURCE}_vs_golden", measured=f"basis={THRESHOLDS['basis']} thresholds_written_at={THRESHOLDS_WRITTEN_AT:.3f} fixture_metrics_started_at={FIXTURE_METRICS_STARTED_AT:.3f} written_before_fixture_metrics={THRESHOLDS_BEFORE}", evidence=str(THRESHOLDS_PATH))
ACCEPT.record("RG-04", "The sun, material and geometry fixtures are each flagged on at least one view", passed=all(bool(verdict.loc[a, "flagged"]) for a in image_fixtures), measured=" ".join(f"{a}={int(verdict.loc[a, 'flagged_views'])}/{int(verdict.loc[a, 'views'])}" for a in image_fixtures), evidence=str(METRICS_PATH))
ACCEPT.record("RG-05", "The missing-buffer fixture fails the buffer check and the label-drift fixture fails the label check as semantic drift", passed=MISSING_FAILED and int(labels_by_arm.loc["label_drift", "semantic_drift_views"]) > 0, measured=f"missing_buffer_failed={MISSING_FAILED} label_drift_semantic_views={int(labels_by_arm.loc['label_drift', 'semantic_drift_views'])}/{int(labels_by_arm.loc['label_drift', 'views'])} label_drift_image_flagged={int(verdict.loc['label_drift', 'flagged_views'])} annotated={'label_drift' in EXPECTED}", evidence=str(LABELS_PATH))
visible_regions = REGIONS[REGIONS["region_visible"]] if len(REGIONS) else REGIONS
reflected_only = REGIONS[~REGIONS["region_visible"]] if len(REGIONS) else REGIONS
ACCEPT.record("RG-06", "Each annotated fixture the suite flags lands in its annotated region at an enrichment, or an outside depletion where the region fills too much of the frame for enrichment to reach it, of at least the detection ratio on the views it breaches where that region is in frame, by changed pixels (a region holding at least one tile of them) or, below one tile of them, by breaching tiles; a breach on a view without the region is reported with the classes it reached", passed=bool(len(visible_regions)) and bool(visible_regions["localized"].all()), measured=f"breached_annotated_views={len(REGIONS)} region_in_frame={len(visible_regions)} localized={int(visible_regions['localized'].sum()) if len(visible_regions) else 0} arms={','.join(annotated_breached) or 'none'} min_enrichment_in_frame={visible_regions['judged_enrichment'].min() if len(visible_regions) else 'none'} tile_resolution_views={int((visible_regions['resolution'] == 'tile').sum()) if len(visible_regions) else 0} region_out_of_frame={';'.join(f'{r.arm}/{r.view}:{r.outside_classes}' for r in reflected_only.itertuples()) or 'none'}", evidence=str(REGIONS_PATH))
ACCEPT.record("RG-07", "The threshold record names every threshold, its floor, its worst view and the artifact it came from, and the embedding ledger records every forward pass", passed=all(k in THRESHOLDS for k in ("ssim_floor", "mapd_ceiling", "tile_mad_ceiling", "embedding_rmse_ceiling", "floors", "worst_views", "basis")) and sum(len(r["inputs"]) for r in LEDGER_RECORDS) == len(EMBEDDINGS), measured=f"threshold_keys_present=True ledger_records={len(LEDGER_RECORDS)} ledger_inputs={sum(len(r['inputs']) for r in LEDGER_RECORDS)} embeddings={len(EMBEDDINGS)}", evidence=str(EMBED_LEDGER))
ACCEPT.record("RG-08", "The anchor accumulates its declared sample count on every view, read back from the renderer, and its frames differ from the golden frames", passed=ANCHOR_EFFECTIVE_SPP >= ANCHOR_SPP and ANCHOR_MOVES, measured=f"anchor_spp={ANCHOR_SPP} effective_spp_min={ANCHOR_EFFECTIVE_SPP} views_differing={int((anchor_rows['mapd'] > 0.0).sum())}/{len(anchor_rows)}", evidence=str(THRESHOLDS_PATH))
label_fixtures = [a for a in ARMS if a not in ("golden", *FLOOR_COMPARISONS, "label_drift") and ARMS[a]["preset"] == GOLDEN_PRESET]
ACCEPT.record("RG-09", "Label breaches are adjudicated: only the relabel fixture shows semantic drift, and every class-share move on the image fixtures is accepted geometry in its annotated region", passed=all(int(labels_by_arm.loc[a, "semantic_drift_views"]) == 0 and int(labels_by_arm.loc[a, "regression_views"]) == 0 for a in label_fixtures), measured=" ".join(f"{a}=semantic:{int(labels_by_arm.loc[a, 'semantic_drift_views'])},geometry:{int(labels_by_arm.loc[a, 'accepted_geometry_views'])},regression:{int(labels_by_arm.loc[a, 'regression_views'])},ties:{int(labels_by_arm.loc[a, 'tie_pixels'])}px" for a in label_fixtures) + f" tie_depth_m={TIE_DEPTH_M}", evidence=str(LABELS_PATH))
preset_repeats = [f"repeat__{preset}" for preset in other_presets]
PRESETS_BEFORE = PRESET_THRESHOLDS_WRITTEN_AT <= FIXTURE_METRICS_STARTED_AT
ACCEPT.record("RG-10", "Every other preset the release ships has its own golden set, and its unchanged repeat passes that preset's thresholds on every view and relabels no pixel, with every preset's thresholds written before any fixture comparison", passed=PRESETS_BEFORE and all(int(verdict.loc[a, "flagged_views"]) == 0 and int(labels_by_arm.loc[a, "relabelled_views"]) == 0 for a in preset_repeats), measured=f"presets={','.join(ALL_PRESETS)} " + (" ".join(f"{a}=flagged:{int(verdict.loc[a, 'flagged_views'])}/{int(verdict.loc[a, 'views'])},relabelled:{int(labels_by_arm.loc[a, 'relabelled_views'])}" for a in preset_repeats) or "no other preset rendered") + f" written_before_fixture_metrics={PRESETS_BEFORE}", evidence=str(METRICS_PATH))
display(ACCEPT.frame())
ACCEPT_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} sheet={ACCEPT_PATH}")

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
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this run", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 9.3 Close-Out
#
# The headline numbers and the artifact paths a restart or a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "target": TARGET,
    "preset": GOLDEN_PRESET,
    "presets": ALL_PRESETS,
    "golden_views": len(GOLDEN_VIEWS),
    "golden_views_all_presets": int(sum(len(v) for v in PRESET_VIEWS.values())),
    "arms": len(ARMS),
    "floor_arm": FLOOR_SOURCE,
    "repeat_identical": REPEAT_IDENTICAL,
    "ssim_floor": THRESHOLDS["ssim_floor"],
    "mapd_ceiling": THRESHOLDS["mapd_ceiling"],
    "tile_mad_ceiling": THRESHOLDS["tile_mad_ceiling"],
    "embedding_rmse_ceiling": THRESHOLDS["embedding_rmse_ceiling"],
    "flagged": {r.arm: int(r.flagged_views) for r in ARM_VERDICTS.itertuples()},
    "label_drift_views": {r.arm: int(r.drifted_views) for r in LABEL_VERDICTS.itertuples()},
    "label_verdicts": {r.arm: {"semantic_drift": int(r.semantic_drift_views), "accepted_geometry": int(r.accepted_geometry_views), "regression": int(r.regression_views)} for r in LABEL_VERDICTS.itertuples()},
    "instance_ties": {r.arm: {"pixels": int(r.tie_pixels), "views": int(r.tie_views), "untied_swaps": int(r.untied_swaps)} for r in LABEL_VERDICTS.itertuples()},
    "anchor_spp_effective": ANCHOR_EFFECTIVE_SPP,
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent",
    "peak_gpu_mib_sampled": round(SAMPLER.peak_gpu_mib(), 1),
    "elapsed_s": round(ELAPSED_S, 1),
}
# the index the publication and the release gate read: each preset's golden set, repeat and thresholds, and the fixtures, relative to this run
def run_relative(path: Path) -> str:
    """A path inside this run, relative to the run directory."""
    return str(Path(path).resolve().relative_to(Path(RUN.root).resolve()))


GOLDEN_INDEX = {"schema": "render_regression_golden_index_v1", "task_card": "G1-18", "target": TARGET, "release_stage": str(RELEASE_STAGE), "views_dir": str(VIEWS_DIR), "fixture_preset": GOLDEN_PRESET, "floor_runs": FLOOR_RUN_IDS, "detect_ratio": DETECT_RATIO, "threshold_scope": THRESHOLD_SCOPE, "spp": TOTAL_SPP, "width": WIDTH, "height": HEIGHT,
                "presets": {preset: {"golden": run_relative(RESULTS["golden" if preset == GOLDEN_PRESET else f"golden__{preset}"].out_dir), "repeat": run_relative(RESULTS["repeat" if preset == GOLDEN_PRESET else f"repeat__{preset}"].out_dir), "floor_arm": PRESET_FLOOR_SOURCES[preset], "thresholds": run_relative(PRESET_THRESHOLD_PATHS[preset]),
                                     "exposure_time_s": PRESET_VIEWS[preset][0]["exposure_time_s"], "views": [v["name"] for v in PRESET_VIEWS[preset]]} for preset in ALL_PRESETS},
                "fixtures": {**{arm: run_relative(RESULTS[arm].out_dir) for arm in ("sun", "gold_roughness", "segment_tilt", "label_drift")}, "missing_buffer": run_relative(FIXTURE_DIR)}, "expected_changes": str(EXPECTED_CHANGES_PATH.relative_to(TEAM_ROOT)), "acceptance_green": ACCEPT.green}
GOLDEN_INDEX_PATH = RUN.write_json(RUN.dir("reports") / "golden_index.json", GOLDEN_INDEX, role="report")
SUMMARY["golden_index"] = run_relative(GOLDEN_INDEX_PATH)
SUMMARY["preset_thresholds"] = {preset: run_relative(path) for preset, path in PRESET_THRESHOLD_PATHS.items()}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE artifacts] golden_index={GOLDEN_INDEX_PATH} thresholds={THRESHOLDS_PATH} metrics={METRICS_PATH} labels={LABELS_PATH} regions={REGIONS_PATH} inventory={INVENTORY_PATH} embeddings={EMBED_OUT} ledger={EMBED_LEDGER} cost={COST_PATH} renders={RUN.dir('renders')}")
print(f"[{EXPERIMENT} done] green={ACCEPT.green} ssim_floor={THRESHOLDS['ssim_floor']:.6f} mapd_ceiling={THRESHOLDS['mapd_ceiling']:.6f} tile_mad_ceiling={THRESHOLDS['tile_mad_ceiling']:.6f} embedding_rmse_ceiling={THRESHOLDS['embedding_rmse_ceiling']:.6f} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
