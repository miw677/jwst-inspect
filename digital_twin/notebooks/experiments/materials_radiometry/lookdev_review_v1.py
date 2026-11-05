# %% [markdown]
# # Look-Dev Review V1
#
# Materials and radiometry study, stage `lookdev_review_v1`. A release candidate can pass every structural check and still render wrong: the v1.3 attempt recessed the primary-mirror faces behind the segment bodies instead of the bodies behind the faces, and every check passed while the mirror rendered as grey composite. This stage builds the candidate exactly as the release gate does, renders it the way a reviewer looks at it (every rig view, a close-up of every component, and a neutral grey plate lit by the same sun), and turns the pixels into verdicts: whether each optical face is the surface actually seen, whether each component's colour agrees with a white-balanced crop of its reference photograph, whether any frame is blank, and whether any coincident pair still fights for depth. The contact sheets it publishes are what a person approves before any long stage runs.
#
# The target comes from `DT_TARGET`, the framing and photograph crops from `config/targets/<target>/lookdev.yaml`. Protocol `research/studies/materials_radiometry/protocols/lookdev_review_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. The Candidate](#3-the-candidate)
# - [4. Cameras, Plates & Preset Scenes](#4-cameras-plates--preset-scenes)
# - [5. Renders](#5-renders)
# - [6. Contact Sheets](#6-contact-sheets)
# - [7. Visual Checks](#7-visual-checks)
# - [8. Report & Close-Out](#8-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness every stage starts from.

# %%
# imports
import json  # records, labels and sidecars
import os  # environment knobs and attempt binding
import platform  # runtime identity
import sys  # interpreter identity
import time  # wall-clock for the stage and each phase
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # every figure
import numpy as np  # buffers, masks and colour statistics
import pandas as pd  # evidence tables
import yaml  # presets, look-dev config and subtree exclusions
from IPython.display import display  # dataframe display
from PIL import Image  # rendered previews and photograph crops
from pxr import Usd, UsdGeom  # preset scene authoring

import dtlib  # package root for the checkout location
from dtlib import allocation, appearance_audit, candidate, config, figures, lookdev, perf, renderstage, report, run, telemetry  # harness
from programs import appearance_fixes  # the fixes settings resolver the gate uses

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "lookdev_review_v1"
STUDY = "materials_radiometry"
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
# The stage runs inside a target build attempt, after the physics overlay and before the validation renders, so it reads the same upstream runs the gate will.

# %%
# bind this run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] not in (EXPERIMENT, "target_build_v1"):
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT} or target_build_v1")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], experiment=ATTEMPT["experiment"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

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
# Every tunable, resolved from the common layer, the appearance audit's layer, the target layer and this experiment's layer (the gate's own stack, so the candidate composes under the gate's settings), then frozen.

# %%
# resolve and freeze the configuration
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / "appearance_audit_v1.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUN_MODE = K.run_mode
PKG_PATH = config.path_resolver(TEAM_ROOT)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
REFERENCE_STAGE = K("REFERENCE_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
RELEASE_NAME = K("RELEASE_NAME", "jwst_inspect_scene_v2")
SUBTREE_SPEC = K("SUBTREE_SPEC", f"config/targets/{TARGET}/subtree_spec.yaml", PKG_PATH)
SUBTREE_OVERLAY_FILE = K("SUBTREE_OVERLAY_FILE", "component_subtrees.usdc", note="the geometry stage's component overlay file, the name the gate composes")
LIGHTING_PRESETS = K("LIGHTING_PRESETS", f"config/targets/{TARGET}/lighting_presets.yaml", PKG_PATH)
LOOKDEV_CONFIG = K("LOOKDEV_CONFIG", f"config/targets/{TARGET}/lookdev.yaml", PKG_PATH)
LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class")
GROUP2_LABEL_ATTRIBUTE = K("GROUP2_LABEL_ATTRIBUTE", "semanticClass")
COMPOSE_MIN_BOUND_FRACTION = K("COMPOSE_MIN_BOUND_FRACTION", 1.0, float, units="fraction")
REPAIR_DEFECT_REGIONS = K("REPAIR_DEFECT_REGIONS", 3, int, units="regions")
CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
APPEARANCE_SPEC = K("APPEARANCE_SPEC", f"config/targets/{TARGET}/appearance_spec.yaml", PKG_PATH)
APPEARANCE_OPTICAL_CLASSES = set(K("APPEARANCE_OPTICAL_CLASSES", "", config.as_str_list))
APPEARANCE_FACETING_CLASSES = set(K("APPEARANCE_FACETING_CLASSES", "", config.as_str_list))
SHADING_NETWORK_JSON = K("SHADING_NETWORK_JSON", "", config.as_path)
MEASURED_ROOT = K("MEASURED_ROOT", "/World/Looks/MeasuredMaterials")
APPEARANCE_THRESHOLDS = appearance_audit.Thresholds(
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
APPEARANCE_FIXES_CONFIG = K("APPEARANCE_FIXES", "", note="target appearance-fixes config; empty composes no fixes overlay")
DETAIL_UV_TILE_M = K("DETAIL_UV_TILE_M", 1.0, float, units="m")
LIGHTING_VARIANT_PRIM = K("LIGHTING_VARIANT_PRIM", "/World/Environment")
LIGHTING_VARIANT_SET = K("LIGHTING_VARIANT_SET", "lighting")
RIG_VIEW_NAMES = K("LOOKDEV_RIG_VIEWS", "", config.as_str_list, note="empty renders every rig view")
PRESET_LIMIT = K("LOOKDEV_PRESETS", 0, int, test=K("LOOKDEV_PRESETS_TEST", 1, int), units="presets", note="zero renders every preset")
WIDTH = K("LOOKDEV_WIDTH", 960, int, units="px", test=K("LOOKDEV_WIDTH_TEST", 480, int, units="px"))
HEIGHT = K("LOOKDEV_HEIGHT", 540, int, units="px", test=K("LOOKDEV_HEIGHT_TEST", 270, int, units="px"))
TOTAL_SPP = K("LOOKDEV_TOTAL_SPP", 64, int, units="samples", test=K("LOOKDEV_TOTAL_SPP_TEST", 16, int, units="samples"))
RENDER_WORKERS = K("LOOKDEV_RENDER_WORKERS", 3, int, units="owners", note="one capture owner per independent preset")
RENDER_REQUIRED_MIB = K("LOOKDEV_RENDER_REQUIRED_MIB", 8104, int, units="MiB", note="per capture owner")
RENDER_TIMEOUT_S = K("LOOKDEV_RENDER_TIMEOUT_S", 3600.0, float, units="s", note="the container step's wall cap, above the measured preset time")
CAMERA_APERTURE_MM = K("LOOKDEV_CAMERA_APERTURE_MM", 20.955, float, units="mm", note="the rig's horizontal aperture, so close-ups share its sensor")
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
EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
REQUIRE_SEMANTIC_CLASSES = K("REQUIRE_SEMANTIC_CLASSES", 2, int, units="classes")
MAX_UNLABELLED_FRACTION = K("MAX_UNLABELLED_FRACTION", 0.01, float, units="fraction")
PLATE_LABEL = K("LOOKDEV_PLATE_LABEL", "lookdev_plate", note="the class the neutral plate carries so its pixels are found by label")
PLATE_REFLECTANCE = K("LOOKDEV_PLATE_REFLECTANCE", 0.18, float, units="fraction", note="diffuse albedo of the neutral plate")
PLATE_SIZE_M = K("LOOKDEV_PLATE_SIZE_M", 2.0, float, units="m")
PLATE_STANDOFF_M = K("LOOKDEV_PLATE_STANDOFF_M", 30.0, float, units="m", note="distance sunward of the target centre")
PLATE_CAMERA_M = K("LOOKDEV_PLATE_CAMERA_M", 3.0, float, units="m")
PLATE_FOCAL_MM = K("LOOKDEV_PLATE_FOCAL_MM", 50.0, float, units="mm")
PLATE_EXPOSURE_S = K("LOOKDEV_PLATE_EXPOSURE_S", 0.00048828125, float, units="s", note="the plate's own exposure; the mirror_specular plate of look-dev job 8042 read a display median of 0.709 unclipped at this time, and the plate's irradiance is the same in every preset")
PLATE_CLIPPED_MAX = K("LOOKDEV_PLATE_CLIPPED_MAX", 0.01, float, units="fraction", note="a plate with more clipped pixels cannot balance anything")
CLEANROOM = K("LOOKDEV_CLEANROOM", True, config.as_bool, note="add the clean-room review preset: the sun and sky switched off and a uniform white surround in their place, the light the reference photographs were taken in")
CLEANROOM_NAME = K("LOOKDEV_CLEANROOM_NAME", "cleanroom", note="the clean-room preset's name; it must not collide with a flight preset")
CLEANROOM_RADIANCE = K("LOOKDEV_CLEANROOM_RADIANCE", 1000.0, float, units="nits", note="the surround's radiance; its level cancels, because the preset is metered on its own plate")
CLEANROOM_KEY_AZIMUTH_DEG = K("LOOKDEV_CLEANROOM_KEY_AZIMUTH_DEG", 0.0, float, units="deg")
CLEANROOM_KEY_ELEVATION_DEG = K("LOOKDEV_CLEANROOM_KEY_ELEVATION_DEG", 90.0, float, units="deg", note="the direction the clean-room plate faces and is placed along; the surround is uniform, so this only keeps the plate clear of the target")
CLEANROOM_PLATE_LINEAR = K("LOOKDEV_CLEANROOM_PLATE_LINEAR", 0.18, float, units="linear", note="the linear value the clean-room plate is metered to: the grey card reads its own reflectance, so white reads white, as in a photograph balanced on its white crop")
CLEANROOM_LADDER = K("LOOKDEV_CLEANROOM_LADDER", "2.0,2e-9,0.3333333333", note="a third-stop ladder on the plate, so the metered plate lands within a sixth of a stop of its target")
EVIDENCE_PRESETS = K("LOOKDEV_EVIDENCE_PRESETS", "cleanroom", config.as_str_list, note="presets whose renders are compared with the photographs; empty compares every preset")
FLOOR_PERCENTILE = K("LOOKDEV_FLOOR_PERCENTILE", 10.0, float, units="percent", note="the lower percentile of a black crop's balanced luminance taken as its diffuse reflectance")
FLOOR_RATIO_MAX = K("LOOKDEV_FLOOR_RATIO_MAX", 1.5, float, units="ratio", note="how far a black family's declared reflectance may sit from its photographed floor, either way")
FLOOR_MAX_EDGE_PX = K("LOOKDEV_FLOOR_MAX_EDGE_PX", 4096, int, units="px", note="black crops are measured at the photograph's full resolution, because a strut is a thin diagonal")
COLOUR_LIMITS = lookdev.ColourLimits(
    dark=K("LOOKDEV_DARK_LINEAR", 0.01, float, units="linear", note="pixels whose brightest channel is below this carry no colour"),
    clip=K("LOOKDEV_CLIP_LINEAR", 0.98, float, units="linear", note="pixels whose brightest channel reaches this are clipped"),
    min_pixels=K("LOOKDEV_MIN_PIXELS", 200, int, units="px"),
    chroma_min=K("LOOKDEV_CHROMA_MIN", 0.08, float, units="saturation"),
    chroma_abs_min=K("LOOKDEV_CHROMA_ABS_MIN", 0.055, float, units="reflectance", note="absolute chroma a colour needs before its hue is compared"),
    hue_tolerance_deg=K("LOOKDEV_HUE_TOLERANCE_DEG", 25.0, float, units="deg"),
    saturation_tolerance=K("LOOKDEV_SATURATION_TOLERANCE", 0.15, float, units="saturation"),
    saturation_relative_tolerance=K("LOOKDEV_SATURATION_RELATIVE_TOLERANCE", 0.25, float, units="fraction", note="saturation allowance as a fraction of the photograph's own, because camera processing inflates strong saturations: gold photographs near 0.97 against about 0.66 for its single-bounce reflectance"),
    white_reflectance=K("LOOKDEV_WHITE_REFLECTANCE", 0.85, float, units="fraction", note="assumed reflectance of the clean-room garments and walls the photograph crops are balanced on"),
)
PHOTO_MAX_EDGE_PX = K("LOOKDEV_PHOTO_MAX_EDGE_PX", 1024, int, units="px")
BLANK_MIN_SUBJECT_FRACTION = K("LOOKDEV_BLANK_MIN_SUBJECT_FRACTION", 0.02, float, units="fraction")
BLANK_MIN_P99_LUMA = K("LOOKDEV_BLANK_MIN_P99_LUMA", 0.02, float, units="linear")
ZFIGHT_ISLAND_PX = K("LOOKDEV_ZFIGHT_ISLAND_PX", 16, int, units="px")
ZFIGHT_MAX_ISLAND_FRACTION = K("LOOKDEV_ZFIGHT_MAX_ISLAND_FRACTION", 0.05, float, units="fraction")
ZFIGHT_MIN_PIXELS = K("LOOKDEV_ZFIGHT_MIN_PIXELS", 50, int, units="px")
SHEET_COLUMNS = K("LOOKDEV_SHEET_COLUMNS", 5, int, units="columns")
FIGURE_DPI = K("LOOKDEV_FIGURE_DPI", 110, int, units="dpi")
APPEARANCE_FIXES_SETTINGS: dict = {}
if APPEARANCE_FIXES_CONFIG:
    APPEARANCE_FIXES_SETTINGS = appearance_fixes.resolve_settings(
        yaml.safe_load(PKG_PATH(APPEARANCE_FIXES_CONFIG).read_text(encoding="utf-8")), K, spec=APPEARANCE_SPEC,
        shading_network=SHADING_NETWORK_JSON if SHADING_NETWORK_JSON and SHADING_NETWORK_JSON.is_file() else None,
        thresholds=APPEARANCE_THRESHOLDS, optical_classes=APPEARANCE_OPTICAL_CLASSES, smooth_classes=APPEARANCE_FACETING_CLASSES,
        label_attribute=CONTRACT_LABEL_ATTRIBUTE, measured_root=MEASURED_ROOT, uv_tile_m=DETAIL_UV_TILE_M,
    )
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
print(f"[PARAMS frozen] run_mode={RUN_MODE} target={TARGET} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} px={WIDTH}x{HEIGHT} spp={TOTAL_SPP} workers={RENDER_WORKERS} fixes={'on' if APPEARANCE_FIXES_SETTINGS else 'off'}")

# %% [markdown]
# ### 2.1 Run Identity & Look-Dev Config
#
# The run opens its own tree under the attempt, and the target's look-dev config is read and summarised: the close-ups, the optical-visibility rules and the photograph crops.

# %%
# open the run and read the look-dev config
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, subdirs=("usd", "renders", "interface"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
FIGURES: dict[str, str] = {}
LOOK = yaml.safe_load(LOOKDEV_CONFIG.read_text(encoding="utf-8"))
if LOOK.get("target") != TARGET:
    raise ValueError(f"{LOOKDEV_CONFIG} is for target {LOOK.get('target')!r}, not {TARGET!r}")
PHOTOS_DIR = Path(LOOK["photos_dir"])
CLOSEUP_SPECS = lookdev.spec_rows(LOOK["closeups"])
OPTICAL_RULES = list(LOOK.get("optical_views", []))
CROPS = list(LOOK.get("crops", []))
FLOORS = list(LOOK.get("floors", []))
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
display(pd.DataFrame(CLOSEUP_SPECS))
display(pd.DataFrame(OPTICAL_RULES))
display(pd.DataFrame([{k: c.get(k) for k in ("id", "photo", "families", "gating")} for c in CROPS]))
display(pd.DataFrame([{k: f.get(k) for k in ("id", "photo", "family")} for f in FLOORS]))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')} closeups={len(CLOSEUP_SPECS)} optical_rules={len(OPTICAL_RULES)} crops={len(CROPS)} gating_crops={sum(1 for c in CROPS if c.get('gating', True))} black_floors={len(FLOORS)}")

# %% [markdown]
# ## 3. The Candidate
#
# ### 3.1 Upstream Runs
#
# Every layer the candidate composes comes from the newest green run of its producing stage in this attempt, the same resolution the gate performs.

# %%
# resolve every upstream artifact the candidate needs
SAMPLER.set_phase("candidate")
UPSTREAM_MODES = ("test", "full") if RUN_MODE == "test" else ("full",)
UPSTREAM_SPEC = candidate.upstream_spec(SUBTREE_OVERLAY_FILE)
stage = report.start("UPSTREAM", runs_root=RUNS_ROOT, modes=",".join(UPSTREAM_MODES), artifacts=len(UPSTREAM_SPEC))
UPSTREAM: dict[str, Path | None] = {}
upstream_rows = []
for role, producer, relative, required in UPSTREAM_SPEC:
    try:
        UPSTREAM[role] = run.Run.latest(RUNS_ROOT, producer, relative, modes=UPSTREAM_MODES, require_green=True)
    except FileNotFoundError:
        if required:
            raise
        UPSTREAM[role] = None
    upstream_rows.append({"role": role, "producer": producer, "relative": relative, "required": required, "path": str(UPSTREAM[role]) if UPSTREAM[role] else "absent"})
    stage.step(role=role, producer=producer, resolved=UPSTREAM[role] is not None)
display(pd.DataFrame(upstream_rows))
stage.done("MEASURED", resolved=sum(1 for p in UPSTREAM.values() if p is not None), of=len(UPSTREAM))

# %% [markdown]
# ### 3.2 Compose, Repair & Fix
#
# The candidate composes over the delivered reference with the composition layer, the topology repair and the appearance fixes, strongest last-authored, through the one builder the gate's steps are drawn from. The fixes report names every coincident pair it separated and which member moved; the z-fight check below re-reads those pairs in the pixels.

# %%
# build the candidate the gate would ship
stage = report.start("CANDIDATE", release=RELEASE_NAME, reference=REFERENCE_STAGE.name, fixes=bool(APPEARANCE_FIXES_SETTINGS))
EXCLUDE_SOURCE_PATHS = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8")).get("exclude_source_paths", [])]
CANDIDATE = candidate.build(
    upstream=UPSTREAM, interface_dir=RUN.dir("interface"), usd_dir=RUN.dir("usd"), reports_dir=RUN.dir("reports"), name=RELEASE_NAME,
    reference_stage=REFERENCE_STAGE, exclude_source_paths=EXCLUDE_SOURCE_PATHS, library_root=LIBRARY_ROOT, label_attribute=CONTRACT_LABEL_ATTRIBUTE,
    label_instance=LABEL_INSTANCE, group2_attribute=GROUP2_LABEL_ATTRIBUTE, min_bound_fraction=COMPOSE_MIN_BOUND_FRACTION, defect_regions=REPAIR_DEFECT_REGIONS,
    fixes_settings=APPEARANCE_FIXES_SETTINGS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT, subtree_overlay_name=SUBTREE_OVERLAY_FILE,
)
for path in [CANDIDATE.path, *CANDIDATE.written]:
    RUN.register(path, role="usd" if path.suffix in (".usda", ".usdc") else "report")
    stage.step(registered=path.name, kib=round(path.stat().st_size / 1024, 1))
FIX_PAIRS = pd.DataFrame(CANDIDATE.fixes.get("pairs", []))
PRIM_FAMILY = lookdev.prim_families(CANDIDATE.path)
stage.step(meshes_with_family=len(PRIM_FAMILY), families=len(set(PRIM_FAMILY.values())))
display(pd.DataFrame([{"layer": p.name, "kib": round(p.stat().st_size / 1024, 1)} for p in CANDIDATE.layers]))
display(FIX_PAIRS)
stage.done("AUTHORED" if CANDIDATE.clean else "FAILED", candidate=CANDIDATE.path.name, layers=len(CANDIDATE.layers), codes=",".join(f"{k}={v}" for k, v in CANDIDATE.exit_codes.items()), bound_fraction=CANDIDATE.compose["verification"]["bound_fraction"], pairs=CANDIDATE.fixes.get("pairs_total", 0), unresolved=CANDIDATE.fixes.get("pairs_unresolved", 0), clean=CANDIDATE.clean)

# %% [markdown]
# ## 4. Cameras, Plates & Preset Scenes
#
# ### 4.1 Rig Views & Close-Ups
#
# The rig's views are the release's own cameras. Each close-up frames one component class from outside its bounds along its declared direction, so every component a reviewer must judge fills a frame at least once.

# %%
# load the rig views and compute the close-up cameras from class bounds
SAMPLER.set_phase("cameras")
stage = report.start("CAMERAS", rig=UPSTREAM["camera_rig_views"].name, closeups=len(CLOSEUP_SPECS))
RIG_VIEWS = renderstage.rig_views(RUN.dir("interface") / "camera_rig_v1.json", names=tuple(RIG_VIEW_NAMES))
BOUNDS = lookdev.class_bounds(CANDIDATE.path, sorted({spec["class"] for spec in CLOSEUP_SPECS}), label_attribute=CONTRACT_LABEL_ATTRIBUTE)
CLOSEUP_VIEWS = lookdev.closeup_views(BOUNDS, CLOSEUP_SPECS, aperture_mm=CAMERA_APERTURE_MM)
camera_rows = [{"view": v["name"], "kind": "rig", "position": [round(x, 2) for x in v["position"]], "look_at": [round(x, 2) for x in v["look_at"]], "focal_mm": v.get("focal_length_mm")} for v in RIG_VIEWS]
camera_rows += [{"view": v["name"], "kind": "closeup", "position": [round(x, 2) for x in v["position"]], "look_at": [round(x, 2) for x in v["look_at"]], "focal_mm": v["focal_length_mm"]} for v in CLOSEUP_VIEWS]
display(pd.DataFrame(camera_rows))
display(pd.DataFrame([{"class": name, "min": [round(x, 2) for x in lo], "max": [round(x, 2) for x in hi]} for name, (lo, hi) in BOUNDS.items()]))
stage.done("MEASURED", rig_views=len(RIG_VIEWS), closeups=len(CLOSEUP_VIEWS), classes_bounded=len(BOUNDS))

# %% [markdown]
# ### 4.2 Camera Layout
#
# Every camera placed around the class bounds it frames, drawn before anything renders, so a camera buried inside the structure shows here first.

# %%
# draw the camera layout around the class bounds
stage = report.start("CAMERA FIGURE", cameras=len(camera_rows))
fig = plt.figure(figsize=(12, 9))
ax3d = fig.add_subplot(1, 1, 1, projection="3d")
for name, (lo, hi) in BOUNDS.items():
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    ax3d.scatter(corners[:, 0], corners[:, 1], corners[:, 2], s=4, alpha=0.4)
    ax3d.text(*(0.5 * (lo + hi)), name, fontsize=6)
for view in [*RIG_VIEWS, *CLOSEUP_VIEWS]:
    eye, target = np.asarray(view["position"]), np.asarray(view["look_at"])
    colour = "#76b900" if view in CLOSEUP_VIEWS else "#61afef"
    ax3d.scatter(*eye, color=colour, s=18)
    ax3d.plot(*np.stack([eye, target]).T, color=colour, linewidth=0.6, alpha=0.6)
    ax3d.text(*eye, view["name"], fontsize=5, color=colour)
ax3d.set_xlabel("X (m)")
ax3d.set_ylabel("Y (m)")
ax3d.set_zlabel("Z (m)")
ax3d.set_title(f"{TARGET}: {len(RIG_VIEWS)} rig cameras (blue) and {len(CLOSEUP_VIEWS)} close-ups (green) around the class bounds")
FIGURES["camera_layout"] = str(figures.publish(fig, RUN.dir("figures") / "camera_layout.png", subject="every look-dev camera and the class bounds it frames, before rendering", sidecar={"run_id": RUN.run_id, "cameras": camera_rows, "bounds": {k: [lo.tolist(), hi.tolist()] for k, (lo, hi) in BOUNDS.items()}}, dpi=FIGURE_DPI))
plt.show()
stage.done("MEASURED", figure=Path(FIGURES["camera_layout"]).name)

# %% [markdown]
# ### 4.3 Neutral Plates & Preset Scenes
#
# Each preset gets one diffuse grey plate facing its sun, sunward of the target and offset past its envelope so the plate neither shadows the target nor is shadowed by it, with a camera that sees only the plate. The preset scene sublayers the plate, the release's presets layer and the candidate, with the preset's lighting variant selected, so the file rendered is a file anyone can open.
#
# The clean-room preset is a review light, not a flight regime: the presets layer's sun and sky are switched off and a uniform white surround lights the candidate, the way the reference photographs were lit. Gold and silver faces then mirror a bright surround and a black surface stays black beside them, which is what a reviewer compares against the photographs; under the flight presets a sunlit black face outshines optics that mirror black space.

# %%
# author a plate, a plate camera and a preset scene per lighting preset
stage = report.start("PRESET SCENES", presets_file=LIGHTING_PRESETS.name, plate_reflectance=PLATE_REFLECTANCE, standoff_m=PLATE_STANDOFF_M)
PRESETS = yaml.safe_load(LIGHTING_PRESETS.read_text(encoding="utf-8"))["presets"]
PRESET_NAMES = list(PRESETS)[:PRESET_LIMIT] if PRESET_LIMIT > 0 else list(PRESETS)
PRESETS_LAYER = RUN.dir("interface") / "lighting_presets_v1.usda"
# hold the stage in a name: a chained temporary drops the stage refcount and expires the prim handle
PRESETS_STAGE = Usd.Stage.Open(str(PRESETS_LAYER))
authored = PRESETS_STAGE.GetPrimAtPath(LIGHTING_VARIANT_PRIM).GetVariantSet(LIGHTING_VARIANT_SET).GetVariantNames()
if sorted(authored) != sorted(PRESETS):
    raise RuntimeError(f"the presets layer carries variants {sorted(authored)} but {LIGHTING_PRESETS.name} names {sorted(PRESETS)}")
all_low = np.min([lo for lo, _ in BOUNDS.values()], axis=0)
all_high = np.max([hi for _, hi in BOUNDS.values()], axis=0)
ENVELOPE_CENTRE = 0.5 * (all_low + all_high)
ENVELOPE_RADIUS_M = 0.5 * float(np.linalg.norm(all_high - all_low))
PLATES: dict[str, dict] = {}
SCENES: dict[str, Path] = {}
CALIBRATION_VIEWS: dict[str, str] = {}
for name in PRESET_NAMES:
    sun = lookdev.sun_direction(PRESETS[name])
    position = lookdev.plate_position(sun, centre=ENVELOPE_CENTRE, envelope_radius_m=ENVELOPE_RADIUS_M, standoff_m=PLATE_STANDOFF_M, size_m=PLATE_SIZE_M)
    plate_layer = lookdev.author_plate(RUN.dir("usd") / f"plate_{name}.usda", sun=sun, position=position, size_m=PLATE_SIZE_M, reflectance=PLATE_REFLECTANCE, label=PLATE_LABEL, label_attribute=CONTRACT_LABEL_ATTRIBUTE, label_instance=LABEL_INSTANCE, group2_attribute=GROUP2_LABEL_ATTRIBUTE)
    view = lookdev.plate_view(f"plate_{name}", position=position, sun=sun, distance_m=PLATE_CAMERA_M, focal_length_mm=PLATE_FOCAL_MM, aperture_mm=CAMERA_APERTURE_MM, exposure_time_s=PLATE_EXPOSURE_S)
    scene_path = RUN.dir("usd") / f"lookdev_{name}.usda"
    lit = Usd.Stage.CreateNew(str(scene_path)) if not scene_path.exists() else Usd.Stage.Open(str(scene_path))
    UsdGeom.SetStageUpAxis(lit, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(lit, CONTRACT_METERS_PER_UNIT)
    lit.GetRootLayer().subLayerPaths = [str(plate_layer), str(PRESETS_LAYER), str(CANDIDATE.path)]
    lit.OverridePrim(LIGHTING_VARIANT_PRIM).GetVariantSet(LIGHTING_VARIANT_SET).SetVariantSelection(name)
    lit.SetDefaultPrim(lit.GetPrimAtPath("/World"))
    lit.GetRootLayer().Save()
    # the rig camera whose optical axis lies closest to the sun photographs a lit subject, so the ladder meters there
    angles = {v["name"]: float(np.degrees(np.arccos(np.clip(np.dot((np.asarray(v["position"]) - np.asarray(v["look_at"])) / np.linalg.norm(np.asarray(v["position"]) - np.asarray(v["look_at"])), sun), -1.0, 1.0)))) for v in RIG_VIEWS}
    CALIBRATION_VIEWS[name] = min(angles, key=angles.get)
    PLATES[name] = {"layer": plate_layer, "view": view, "position": position.tolist(), "sun": sun.tolist()}
    SCENES[name] = scene_path
    for path in (plate_layer, scene_path):
        RUN.register(path, role="usd")
    stage.step(preset=name, sun=[round(x, 3) for x in sun], plate=[round(x, 1) for x in position], calibration_view=CALIBRATION_VIEWS[name], camera_sun_angle_deg=round(angles[CALIBRATION_VIEWS[name]], 1))
if CLEANROOM:
    # the review surround: every presets-layer light off, one white dome on, metered on its own plate
    name = CLEANROOM_NAME
    if name in PRESETS:
        raise ValueError(f"the clean-room preset name {name!r} collides with a flight preset in {LIGHTING_PRESETS.name}")
    key = lookdev.direction(CLEANROOM_KEY_AZIMUTH_DEG, CLEANROOM_KEY_ELEVATION_DEG)
    position = lookdev.plate_position(key, centre=ENVELOPE_CENTRE, envelope_radius_m=ENVELOPE_RADIUS_M, standoff_m=PLATE_STANDOFF_M, size_m=PLATE_SIZE_M)
    plate_layer = lookdev.author_plate(RUN.dir("usd") / f"plate_{name}.usda", sun=key, position=position, size_m=PLATE_SIZE_M, reflectance=PLATE_REFLECTANCE, label=PLATE_LABEL, label_attribute=CONTRACT_LABEL_ATTRIBUTE, label_instance=LABEL_INSTANCE, group2_attribute=GROUP2_LABEL_ATTRIBUTE)
    view = lookdev.plate_view(f"plate_{name}", position=position, sun=key, distance_m=PLATE_CAMERA_M, focal_length_mm=PLATE_FOCAL_MM, aperture_mm=CAMERA_APERTURE_MM, exposure_time_s=None)
    light_layer = lookdev.author_cleanroom(RUN.dir("usd") / f"{name}_light.usda", radiance=CLEANROOM_RADIANCE)
    scene_path = RUN.dir("usd") / f"lookdev_{name}.usda"
    lit = Usd.Stage.CreateNew(str(scene_path)) if not scene_path.exists() else Usd.Stage.Open(str(scene_path))
    UsdGeom.SetStageUpAxis(lit, CONTRACT_UP_AXIS)
    UsdGeom.SetStageMetersPerUnit(lit, CONTRACT_METERS_PER_UNIT)
    lit.GetRootLayer().subLayerPaths = [str(plate_layer), str(light_layer), str(PRESETS_LAYER), str(CANDIDATE.path)]
    lit.OverridePrim(LIGHTING_VARIANT_PRIM).GetVariantSet(LIGHTING_VARIANT_SET).SetVariantSelection(PRESET_NAMES[0])
    switched_off = lookdev.scene_lights(lit, LIGHTING_VARIANT_PRIM)
    if not switched_off:
        raise RuntimeError(f"{LIGHTING_VARIANT_PRIM} carries no lights under variant {PRESET_NAMES[0]}; the clean-room scene would not replace the sun")
    for light in switched_off:
        lit.OverridePrim(light).SetActive(False)
    lit.SetDefaultPrim(lit.GetPrimAtPath("/World"))
    lit.GetRootLayer().Save()
    CALIBRATION_VIEWS[name] = view["name"]
    PLATES[name] = {"layer": plate_layer, "view": view, "position": position.tolist(), "sun": key.tolist()}
    SCENES[name] = scene_path
    for path in (plate_layer, light_layer, scene_path):
        RUN.register(path, role="usd")
    stage.step(preset=name, key=[round(x, 3) for x in key], plate=[round(x, 1) for x in position], calibration_view=view["name"], radiance_nits=CLEANROOM_RADIANCE, lights_off=switched_off)
EVIDENCE_PRESET_SET = set(EVIDENCE_PRESETS) or set(SCENES)
if not EVIDENCE_PRESET_SET <= set(SCENES):
    raise ValueError(f"evidence presets {sorted(EVIDENCE_PRESET_SET - set(SCENES))} are not rendered; rendered presets are {sorted(SCENES)}")
display(pd.DataFrame([{"preset": n, "sun": [round(x, 3) for x in p["sun"]], "plate": [round(x, 1) for x in p["position"]], "calibration_view": CALIBRATION_VIEWS[n], "scene": SCENES[n].name} for n, p in PLATES.items()]))
stage.done("AUTHORED", presets=len(SCENES), envelope_radius_m=round(ENVELOPE_RADIUS_M, 2), evidence_presets=sorted(EVIDENCE_PRESET_SET))

# %% [markdown]
# ## 5. Renders
#
# ### 5.1 One Capture Owner Per Preset
#
# Each preset is an independent launch: the ladder brackets the exposure on the preset's metering view, then every rig view, every close-up and the plate render at that one exposure with every annotator, fresh and never from a cache, so the plate and the components share the light and the exposure that balance them.

# %%
# render every preset's look-dev set as parallel container steps
SAMPLER.set_phase("renders")
workers = min(RENDER_WORKERS, len(SCENES))
stage = report.start("RENDERS", presets=len(SCENES), workers=workers, required_mib=RENDER_REQUIRED_MIB * workers, px=f"{WIDTH}x{HEIGHT}", spp=TOTAL_SPP, ladder=EXPOSURE_LADDER)
allocation.require(GRANTED, RENDER_REQUIRED_MIB * workers, what=f"{workers} look-dev capture owners at {WIDTH}x{HEIGHT}")
RENDER_ROOT = RUN.dir("renders") / "lookdev"
# the clean-room preset meters its own plate to the grey card's value on a finer ladder; the flight presets keep theirs
PRESET_KNOBS = {name: {**K.values(), "EXPOSURE_TARGET_MEDIAN": lookdev.srgb_encode(CLEANROOM_PLATE_LINEAR), "EXPOSURE_LADDER": CLEANROOM_LADDER} if CLEANROOM and name == CLEANROOM_NAME else K.values() for name in SCENES}
for name in SCENES:
    print(f"[RENDERS metering] preset={name} view={CALIBRATION_VIEWS[name]} target_median={float(PRESET_KNOBS[name]['EXPOSURE_TARGET_MEDIAN']):.4f} ladder={PRESET_KNOBS[name]['EXPOSURE_LADDER']}")
REQUESTS = {
    name: {
        "name": f"lookdev_{name}", "stage_path": scene_path,
        "views": [{**view, "tag": name} for view in RIG_VIEWS] + [{**view, "tag": name} for view in CLOSEUP_VIEWS] + [{**PLATES[name]["view"], "tag": name}],
        "out_dir": RENDER_ROOT / name, "log_path": RUN.dir("logs") / f"capture_{name}.log",
        "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": PRESET_KNOBS[name],
        "exposure_mode": "ladder", "exposure_time_s": float(PRESET_KNOBS[name]["EXPOSURE_LADDER"].split(",")[0]), "calibration_view": CALIBRATION_VIEWS[name],
        "require_semantic_classes": REQUIRE_SEMANTIC_CLASSES, "max_unlabelled_fraction": MAX_UNLABELLED_FRACTION, "timeout_s": RENDER_TIMEOUT_S, "cache": None,
    }
    for name, scene_path in SCENES.items()
}
CAPTURES = renderstage.capture_many(REQUESTS, workers=workers)
for name, result in CAPTURES.items():
    stage.step(preset=name, status=result.status, views=result.report.get("views", 0), elapsed_s=round(result.elapsed_s, 1), reason=result.reason or "none")
CAPTURE_TABLE = pd.DataFrame([{"preset": name, "status": r.status, "views": r.report.get("views", 0), "elapsed_s": round(r.elapsed_s, 1), "peak_mib": (r.report.get("memory_peak") or {}).get("peak_process_mib"), "log": str(r.log_path), "reason": r.reason} for name, r in CAPTURES.items()])
display(CAPTURE_TABLE)
CAPTURES_OK = bool((CAPTURE_TABLE["status"] == "MEASURED").all())
if not CAPTURES_OK:
    raise RuntimeError(f"look-dev captures failed: {CAPTURE_TABLE[CAPTURE_TABLE['status'] != 'MEASURED'][['preset', 'status', 'reason', 'log']].to_dict(orient='records')}")
stage.done("RENDERED", presets=len(CAPTURES), measured=int((CAPTURE_TABLE["status"] == "MEASURED").sum()))

# %% [markdown]
# ### 5.2 Exposure Each Preset Chose
#
# The exposure each ladder settled on, read back from the render sidecars, because a colour comparison is only meaningful at the exposure the frame was actually taken at.

# %%
# read the chosen exposure per preset from its sidecars
stage = report.start("EXPOSURE", presets=len(CAPTURES))
exposure_rows = []
for name in SCENES:
    sidecar = json.loads((RENDER_ROOT / name / f"{CALIBRATION_VIEWS[name]}.sidecar.json").read_text(encoding="utf-8"))
    exposure_rows.append({"preset": name, "calibration_view": CALIBRATION_VIEWS[name], **{k: sidecar["exposure"].get(k) for k in ("exposure_time_s", "tonemap_op", "film_iso", "f_number", "srgb_to_gamma")}, "rgb_median": (sidecar.get("rgb_stats") or {}).get("median")})
    stage.step(preset=name, exposure_time_s=sidecar["exposure"].get("exposure_time_s"))
EXPOSURES = pd.DataFrame(exposure_rows)
display(EXPOSURES)
stage.done("MEASURED", presets=len(EXPOSURES))

# %% [markdown]
# ## 6. Contact Sheets
#
# ### 6.1 Every View Under Every Preset
#
# One sheet per preset with every rig view, every close-up and the plate, each titled with its view name, at the rendered pixels. These sheets are what a person approves before the release chain runs.

# %%
# publish one contact sheet per preset
SAMPLER.set_phase("sheets")
stage = report.start("CONTACT SHEETS", presets=len(SCENES), columns=SHEET_COLUMNS)
VIEW_NAMES = [v["name"] for v in RIG_VIEWS] + [v["name"] for v in CLOSEUP_VIEWS]
for name in SCENES:
    views = [*VIEW_NAMES, PLATES[name]["view"]["name"]]
    rows = int(np.ceil(len(views) / SHEET_COLUMNS))
    fig, axes = plt.subplots(rows, SHEET_COLUMNS, figsize=(4.0 * SHEET_COLUMNS, 2.4 * rows))
    for axis, view in zip(axes.ravel(), views):
        axis.imshow(np.load(RENDER_ROOT / name / f"{view}__rgb.npy")[..., :3])
        axis.set_title(view, fontsize=8)
        axis.set_axis_off()
    for axis in axes.ravel()[len(views):]:
        axis.set_axis_off()
    fig.suptitle(f"{TARGET} {RELEASE_NAME} look-dev, preset {name}, {WIDTH}x{HEIGHT} at {TOTAL_SPP} spp, exposure {EXPOSURES.set_index('preset').loc[name, 'exposure_time_s']} s")
    fig.tight_layout()
    FIGURES[f"sheet_{name}"] = str(figures.publish(fig, RUN.dir("figures") / f"contact_sheet_{name}.png", subject=f"every look-dev view of the candidate under the {name} preset", sidecar={"run_id": RUN.run_id, "preset": name, "views": views, "exposure": EXPOSURES.set_index("preset").loc[name].to_dict(), "scene": str(SCENES[name])}, dpi=FIGURE_DPI))
    plt.show()
    stage.step(preset=name, views=len(views), figure=Path(FIGURES[f"sheet_{name}"]).name)
stage.done("MEASURED", sheets=len(SCENES))

# %% [markdown]
# ### 6.2 The Photograph Crops
#
# Every cited photograph with its component crop outlined in green and its white-balance crop in white, so the reviewer can see that each box holds what its row claims.

# %%
# outline every crop on its photograph
stage = report.start("CROP PROOF", crops=len(CROPS))
tiles = lookdev.crop_proof(PHOTOS_DIR, CROPS, max_edge_px=PHOTO_MAX_EDGE_PX)
columns = min(3, len(tiles))
rows = int(np.ceil(len(tiles) / columns))
fig, axes = plt.subplots(rows, columns, figsize=(6.0 * columns, 4.6 * rows), squeeze=False)
for axis, (title, tile) in zip(axes.ravel(), tiles):
    axis.imshow(tile)
    axis.set_title(title, fontsize=8)
    axis.set_axis_off()
for axis in axes.ravel()[len(tiles):]:
    axis.set_axis_off()
fig.suptitle(f"{TARGET}: component crops (green) and white-balance crops (white) on the reference photographs")
fig.tight_layout()
FIGURES["crop_proof"] = str(figures.publish(fig, RUN.dir("figures") / "photo_crops.png", subject="the component and white-balance crops on every cited reference photograph", sidecar={"run_id": RUN.run_id, "crops": CROPS, "photos_dir": str(PHOTOS_DIR)}, dpi=FIGURE_DPI))
plt.show()
stage.done("MEASURED", photos=len(tiles))

# %% [markdown]
# ## 7. Visual Checks
#
# ### 7.1 The Plate Each Preset Balances Against
#
# The plate's linear colour is the preset's light as the camera recorded it. A plate that clipped cannot balance anything, so it fails loudly here rather than skewing every colour below.

# %%
# measure each preset's plate
SAMPLER.set_phase("checks")
stage = report.start("PLATES", presets=len(SCENES), clipped_max=PLATE_CLIPPED_MAX)
PLATE_TABLE = pd.DataFrame([{"preset": name, **lookdev.plate_colour(RENDER_ROOT / name, PLATES[name]["view"]["name"], label=PLATE_LABEL, limits=COLOUR_LIMITS)} for name in SCENES])
PLATE_TABLE["passed"] = (PLATE_TABLE["clipped_fraction"] <= PLATE_CLIPPED_MAX) & (PLATE_TABLE["kept"] >= COLOUR_LIMITS.min_pixels)
display(PLATE_TABLE)
for row in PLATE_TABLE.itertuples():
    stage.step(preset=row.preset, rgb=[round(v, 4) for v in row.rgb], clipped=round(row.clipped_fraction, 4), passed=row.passed)
stage.done("MEASURED", passed=int(PLATE_TABLE["passed"].sum()), of=len(PLATE_TABLE))

# %% [markdown]
# ### 7.2 Optical Faces Seen
#
# In each declared view the optical class must hold its share of the pixels it competes for with the bodies behind it, and where declared be the frame's dominant class. The v1.1 release and the v1.3 attempt both fail this in every preset: the segment bodies hold over 98 percent of the mirror pixels.

# %%
# score optical visibility per preset
stage = report.start("OPTICAL VISIBILITY", rules=len(OPTICAL_RULES), presets=len(SCENES))
VISIBILITY = pd.DataFrame([{"preset": name, **row} for name in SCENES for row in lookdev.optical_visibility(RENDER_ROOT / name, OPTICAL_RULES)])
display(VISIBILITY)
for row in VISIBILITY.itertuples():
    stage.step(preset=row.preset, view=row.view, share=round(row.share, 4), dominant=row.dominant_class, passed=row.passed)
stage.done("MEASURED", passed=int(VISIBILITY["passed"].sum()), of=len(VISIBILITY))

# %% [markdown]
# ### 7.3 Component Colour Against The Plate
#
# Per preset, view and material family (the bound material a colour is specified per), the median linear colour of the family's unclipped, non-black pixels per second of exposure, divided by the plate's and scaled by the plate's reflectance: hue, saturation and chroma on a reflectance scale, with the sunlight's own colour divided out. The plate is taken at its own fixed exposure because it faces the sun in every preset. The same table per semantic class follows, because a class spans several families.

# %%
# measure every family's and every class's plate-balanced colour
stage = report.start("COMPONENT COLOUR", presets=len(SCENES), views=len(VIEW_NAMES), families=len(set(PRIM_FAMILY.values())))
family_rows, class_rows = [], []
for name in SCENES:
    plate_rgb = np.asarray(PLATE_TABLE.set_index("preset").loc[name, "rgb"], dtype=np.float64)
    preset_families = lookdev.family_colour_table(RENDER_ROOT / name, VIEW_NAMES, prim_family=PRIM_FAMILY, plate_rgb=plate_rgb, plate_reflectance=PLATE_REFLECTANCE, limits=COLOUR_LIMITS)
    preset_classes = lookdev.class_colour_table(RENDER_ROOT / name, VIEW_NAMES, plate_rgb=plate_rgb, plate_reflectance=PLATE_REFLECTANCE, limits=COLOUR_LIMITS, skip=(PLATE_LABEL,))
    family_rows += [{"preset": name, **row} for row in preset_families]
    class_rows += [{"preset": name, **row} for row in preset_classes]
    stage.step(preset=name, family_rows=len(preset_families), class_rows=len(preset_classes))
FAMILY_COLOUR = pd.DataFrame(family_rows)
CLASS_COLOUR = pd.DataFrame(class_rows)
for frame, stem in ((FAMILY_COLOUR, "family_colour"), (CLASS_COLOUR, "class_colour")):
    frame.to_csv(RUN.dir("reports") / f"{stem}.csv", index=False)
    RUN.register(RUN.dir("reports") / f"{stem}.csv", role="report")


def colour_summary(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    """Kept-pixel-weighted hue, saturation and reflectance per family or class across every view and preset."""
    rows = []
    for value, group in frame.groupby(key):
        hue, saturation, _rgb = lookdev.aggregate_colour(group.to_dict("records"))
        rows.append({key: value, "views": group["view"].nunique(), "kept_px": int(group["kept"].sum()), "hue_deg": round(hue, 1), "saturation": round(saturation, 3), "reflectance": round(float(np.average(group["reflectance"], weights=group["kept"])), 4)})
    return pd.DataFrame(rows)


display(colour_summary(FAMILY_COLOUR, "family"))
display(colour_summary(CLASS_COLOUR, "class"))
stage.done("MEASURED", family_rows=len(FAMILY_COLOUR), families=FAMILY_COLOUR["family"].nunique(), class_rows=len(CLASS_COLOUR))

# %% [markdown]
# ### 7.4 Colour Evidence
#
# For every crop, each family it names is aggregated over every look-dev view of the evidence presets (the clean-room preset by default, because the photographs were taken in a lit clean room), or of the presets the crop names itself, and compared with the crop balanced on its white crop. A render colour carries a hue when its saturation clears the floor; a photograph's must also clear the absolute chroma floor, because room light tints a dark surface. Both neutral, or the same hue within tolerance at a saturation within the allowance, is consistent. A family a gating crop names that never shows fails, because an unseen component cannot be judged. A crop whose surface carries a pattern finer than most views resolve (a cell field on a coloured substrate) names the pattern's feature size and its span in the full-size photograph; it is then judged only in views that sample the feature at least as finely as this check samples the photograph, because a median over blended pixels is not the median the resolved photograph gives, and a crop no view resolves fails as unresolved.

# %%
# compare each cited family with its photograph crop
stage = report.start("COLOUR EVIDENCE", crops=len(CROPS), presets=sorted(EVIDENCE_PRESET_SET), hue_tol_deg=COLOUR_LIMITS.hue_tolerance_deg, sat_tol=COLOUR_LIMITS.saturation_tolerance, sat_rel_tol=COLOUR_LIMITS.saturation_relative_tolerance)
EVIDENCE_COLOUR = FAMILY_COLOUR[FAMILY_COLOUR["preset"].isin(EVIDENCE_PRESET_SET)]
evidence_rows = []
for crop in CROPS:
    photo = lookdev.photo_colour(PHOTOS_DIR / crop["photo"], crop["box"], white_box=crop.get("white_box"), max_edge_px=PHOTO_MAX_EDGE_PX, limits=COLOUR_LIMITS)
    # a crop may name its own presets where the default surround cannot stand in for the photographed one
    crop_presets = set(crop.get("presets", [])) or EVIDENCE_PRESET_SET
    unknown = crop_presets - set(SCENES) - set(PRESETS)
    if unknown:
        raise ValueError(f"crop {crop['id']} names presets {sorted(unknown)} that the lighting presets do not define; rendered presets are {sorted(SCENES)}")
    # a defined preset left out by the preset limit (a test run renders the first LOOKDEV_PRESETS_TEST) leaves the crop unjudged rather than judged on part of its presets
    held_back = sorted(crop_presets - set(SCENES)) if PRESET_LIMIT > 0 else []
    if crop_presets - set(SCENES) and not held_back:
        raise ValueError(f"crop {crop['id']} names presets {sorted(crop_presets - set(SCENES))} that a run rendering every preset did not render")
    # a crop naming its pattern's feature is judged where the render samples that feature as finely as the check samples the photograph
    required_px = lookdev.photo_feature_px(PHOTOS_DIR / crop["photo"], crop["feature_photo_px"], max_edge_px=PHOTO_MAX_EDGE_PX) if "feature_m" in crop else None
    for family in crop["families"]:
        rows = FAMILY_COLOUR[(FAMILY_COLOUR["family"] == family) & FAMILY_COLOUR["preset"].isin(crop_presets)].to_dict("records")
        excluded = 0
        if required_px is not None:
            resolving = [r for r in rows if np.isfinite(r["px_per_m"]) and float(crop["feature_m"]) * r["px_per_m"] >= required_px]
            excluded, rows = len(rows) - len(resolving), resolving
            print(f"[COLOUR EVIDENCE resolution] crop={crop['id']} family={family} feature_m={crop['feature_m']} required_px={required_px:.2f} views_kept={len(rows)} views_excluded={excluded}", flush=True)
        if held_back:
            hue, saturation, rgb, verdict, reason = float("nan"), float("nan"), np.full(3, np.nan), "not_rendered", f"presets {held_back} are held back by the preset limit {PRESET_LIMIT}"
        elif rows:
            hue, saturation, rgb = lookdev.aggregate_colour(rows)
            verdict, reason = lookdev.colour_verdict(rgb, np.asarray(photo["rgb"]), limits=COLOUR_LIMITS)
        elif excluded:
            hue, saturation, rgb, verdict, reason = float("nan"), float("nan"), np.full(3, np.nan), "unresolved", f"no look-dev view of {sorted(crop_presets)} samples the {crop['feature_m']} m feature at the {required_px:.1f} px the photograph gives it; {excluded} views see it coarser"
        else:
            hue, saturation, rgb, verdict, reason = float("nan"), float("nan"), np.full(3, np.nan), "unmeasured", f"no {family} pixels in any look-dev view of {sorted(crop_presets)}"
        evidence_rows.append({
            "crop": crop["id"], "family": family, "gating": bool(crop.get("gating", True)), "presets": ",".join(sorted(crop_presets)), "render_hue": hue, "render_saturation": saturation, "render_reflectance": float(rgb @ lookdev.REC709_LUMA) if rows else float("nan"),
            "photo_hue": photo["hue_deg"], "photo_saturation": photo["saturation"], "photo_chroma": photo["chroma"], "verdict": verdict, "reason": reason, "render_views": len({(r["preset"], r["view"]) for r in rows}),
            "required_feature_px": required_px if required_px is not None else float("nan"), "views_excluded_unresolved": excluded,
        })
        stage.step(crop=crop["id"], family=family, verdict=verdict, reason=reason)
EVIDENCE = pd.DataFrame(evidence_rows)
EVIDENCE["passed"] = (EVIDENCE["verdict"] == "consistent") | ~EVIDENCE["gating"] | (EVIDENCE["verdict"] == "not_rendered")
EVIDENCE_PATH = RUN.dir("reports") / "colour_evidence.csv"
EVIDENCE.to_csv(EVIDENCE_PATH, index=False)
RUN.register(EVIDENCE_PATH, role="report")
display(EVIDENCE)
stage.done("MEASURED", pairs=len(EVIDENCE), consistent=int((EVIDENCE["verdict"] == "consistent").sum()), gating_failed=int((~EVIDENCE["passed"]).sum()))

# %% [markdown]
# #### 7.4.1 Black Floors
#
# A hue check cannot see a black that is too bright: both sides are neutral. Each black family's declared reflectance is compared with the diffuse floor of a photographed component that renders in that family, the lower percentile of the crop's white-balanced luminance; the median beside it carries the room's reflection in the gloss, and the family's rendered clean-room reflectance is shown for reading, not judged, because the render mirrors a uniform surround where the photograph mirrors a mixed room.

# %%
# compare each black family's declared reflectance with its photographed floor
stage = report.start("BLACK FLOORS", floors=len(FLOORS), percentile=FLOOR_PERCENTILE, ratio_max=FLOOR_RATIO_MAX)
SPEC_FAMILIES = yaml.safe_load(APPEARANCE_SPEC.read_text(encoding="utf-8"))["families"]
floor_rows = []
for floor in FLOORS:
    family = floor["family"]
    if family not in SPEC_FAMILIES or "reflectance" not in SPEC_FAMILIES[family]:
        raise ValueError(f"floor {floor['id']} names family {family}, which {APPEARANCE_SPEC.name} does not declare with a reflectance")
    measured = lookdev.photo_floor(PHOTOS_DIR / floor["photo"], floor["boxes"], white_box=floor["white_box"], percentile=FLOOR_PERCENTILE, max_edge_px=FLOOR_MAX_EDGE_PX, limits=COLOUR_LIMITS)
    declared = float(SPEC_FAMILIES[family]["reflectance"]["value"])
    ratio = declared / measured["floor"] if measured["floor"] > 0 else float("inf")
    rendered = EVIDENCE_COLOUR[EVIDENCE_COLOUR["family"] == family]
    floor_rows.append({
        "floor": floor["id"], "family": family, "photo": floor["photo"], "pixels": measured["pixels"], "photo_floor": measured["floor"], "photo_median": measured["median"],
        "declared": declared, "ratio": ratio, "rendered_cleanroom": float(np.average(rendered["reflectance"], weights=rendered["kept"])) if len(rendered) and rendered["kept"].sum() > 0 else float("nan"),
        "passed": bool(1.0 / FLOOR_RATIO_MAX <= ratio <= FLOOR_RATIO_MAX),
    })
    stage.step(floor=floor["id"], family=family, photo_floor=round(measured["floor"], 4), photo_median=round(measured["median"], 4), declared=declared, ratio=round(ratio, 3))
FLOOR_TABLE = pd.DataFrame(floor_rows, columns=["floor", "family", "photo", "pixels", "photo_floor", "photo_median", "declared", "ratio", "rendered_cleanroom", "passed"])
# a target without floors still yields a boolean column the acceptance row can negate
FLOOR_TABLE["passed"] = FLOOR_TABLE["passed"].astype(bool)
FLOOR_PATH = RUN.dir("reports") / "black_floor.csv"
FLOOR_TABLE.to_csv(FLOOR_PATH, index=False)
RUN.register(FLOOR_PATH, role="report")
display(FLOOR_TABLE)
stage.done("MEASURED", floors=len(FLOOR_TABLE), passed=int(FLOOR_TABLE["passed"].sum()), path=FLOOR_PATH.name)

# %% [markdown]
# ### 7.5 Photograph Beside Render
#
# Each crop's photograph region beside the same family cropped from the view that shows most of it in each preset, so the colour verdict can be checked by eye.

# %%
# place each photograph crop beside the rendered family
stage = report.start("PHOTO BESIDE RENDER", crops=len(CROPS), presets=len(SCENES))


def photo_region(crop: dict) -> np.ndarray:
    """The crop's region of its photograph, reduced for display."""
    image = Image.open(PHOTOS_DIR / crop["photo"]).convert("RGB")
    image.thumbnail((PHOTO_MAX_EDGE_PX, PHOTO_MAX_EDGE_PX))
    array = np.asarray(image)
    x0, y0, x1, y1 = crop["box"]
    return array[int(y0 * array.shape[0]):int(np.ceil(y1 * array.shape[0])), int(x0 * array.shape[1]):int(np.ceil(x1 * array.shape[1]))]


def render_region(preset: str, crop: dict) -> tuple[np.ndarray | None, str]:
    """The view showing most pixels of the crop's first visible family, cropped to that family's pixels."""
    for family in crop["families"]:
        shown = FAMILY_COLOUR[(FAMILY_COLOUR["preset"] == preset) & (FAMILY_COLOUR["family"] == family)]
        if not len(shown):
            continue
        view = shown.sort_values("pixels", ascending=False).iloc[0]["view"]
        mask = lookdev.family_masks(RENDER_ROOT / preset, view, PRIM_FAMILY)[family]
        rows_idx, cols_idx = np.where(mask)
        rgb = np.load(RENDER_ROOT / preset / f"{view}__rgb.npy")[..., :3]
        return rgb[rows_idx.min():rows_idx.max() + 1, cols_idx.min():cols_idx.max() + 1], f"{view} / {family}"
    return None, "not visible"


fig, axes = plt.subplots(len(CROPS), 1 + len(SCENES), figsize=(3.6 * (1 + len(SCENES)), 2.6 * len(CROPS)), squeeze=False)
for row_index, crop in enumerate(CROPS):
    verdicts = EVIDENCE[EVIDENCE["crop"] == crop["id"]]
    axes[row_index, 0].imshow(photo_region(crop))
    axes[row_index, 0].set_title(f"{crop['id']} ({'gating' if crop.get('gating', True) else 'shown only'})\n{', '.join(f'{r.family}: {r.verdict}' for r in verdicts.itertuples())}", fontsize=7)
    for column, preset in enumerate(SCENES, start=1):
        region, label = render_region(preset, crop)
        if region is not None:
            axes[row_index, column].imshow(region)
        axes[row_index, column].set_title(f"{preset}: {label}", fontsize=7)
    for axis in axes[row_index]:
        axis.set_axis_off()
    stage.step(crop=crop["id"], row=row_index + 1, of=len(CROPS))
fig.suptitle(f"{TARGET}: reference photograph crop beside the rendered family in every preset")
fig.tight_layout()
FIGURES["photo_beside_render"] = str(figures.publish(fig, RUN.dir("figures") / "photo_beside_render.png", subject="each reference crop beside the same material family rendered under every preset", sidecar={"run_id": RUN.run_id, "evidence": EVIDENCE.to_dict(orient="records")}, dpi=FIGURE_DPI))
plt.show()
stage.done("MEASURED", rows=len(CROPS))

# %% [markdown]
# ### 7.6 Blank Frames
#
# A frame with almost no labelled geometry, or whose brightest subject pixels are near black, shows nothing a reviewer can judge. A view dark under one preset can be physics, the telescope side sits in the sunshield's shadow when the Sun is on the hot side, so a view fails only when it is blank under every preset, which is a framing defect.

# %%
# score every view for blankness
stage = report.start("BLANK FRAMES", views=len(VIEW_NAMES), presets=len(SCENES), min_subject=BLANK_MIN_SUBJECT_FRACTION, min_p99=BLANK_MIN_P99_LUMA)
BLANK = pd.DataFrame([{"preset": name, **row} for name in SCENES for row in lookdev.blank_frames(RENDER_ROOT / name, VIEW_NAMES, min_subject_fraction=BLANK_MIN_SUBJECT_FRACTION, min_p99_luma=BLANK_MIN_P99_LUMA)])
LIT_VIEWS = BLANK.groupby("view")["passed"].any()
NEVER_LIT = sorted(LIT_VIEWS[~LIT_VIEWS].index)
display(BLANK[~BLANK["passed"]] if (~BLANK["passed"]).any() else BLANK.describe())
stage.done("MEASURED", dark_frames=int((~BLANK["passed"]).sum()), of=len(BLANK), never_lit=",".join(NEVER_LIT) or "none")

# %% [markdown]
# ### 7.7 Depth Fighting
#
# Every coincident pair the fixes separated is re-read in the instance buffer of every view where both members show: the fraction of their pixels lying in small islands, which two surfaces at one depth produce and a clean separation does not.

# %%
# measure depth-fight islands for every separated pair
stage = report.start("Z-FIGHT", pairs=len(FIX_PAIRS), island_px=ZFIGHT_ISLAND_PX, max_fraction=ZFIGHT_MAX_ISLAND_FRACTION)
PAIRS = [(row["a"], row["b"]) for row in CANDIDATE.fixes.get("pairs", [])]
ZFIGHT = pd.DataFrame([{"preset": name, **row} for name in SCENES for view in VIEW_NAMES for row in lookdev.zfight(RENDER_ROOT / name, view, PAIRS, island_px=ZFIGHT_ISLAND_PX, min_pixels=ZFIGHT_MIN_PIXELS)])
if len(ZFIGHT):
    ZFIGHT["passed"] = ZFIGHT["island_fraction"] <= ZFIGHT_MAX_ISLAND_FRACTION
    display(ZFIGHT.sort_values("island_fraction", ascending=False).head(20))
else:
    ZFIGHT = pd.DataFrame(columns=["preset", "view", "a", "b", "island_fraction", "passed"])
    print("[Z-FIGHT] no separated pair shows both members in any view")
ZFIGHT_PATH = RUN.dir("reports") / "zfight.csv"
ZFIGHT.to_csv(ZFIGHT_PATH, index=False)
RUN.register(ZFIGHT_PATH, role="report")
stage.done("MEASURED", measured=len(ZFIGHT), failed=int((~ZFIGHT["passed"].astype(bool)).sum()) if len(ZFIGHT) else 0, worst=round(float(ZFIGHT["island_fraction"].max()), 4) if len(ZFIGHT) else 0.0)

# %% [markdown]
# ## 8. Report & Close-Out
#
# ### 8.1 Acceptance
#
# The protocol's criteria, each computed from this run's own records.

# %%
# evaluate the acceptance criteria
# a crop whose presets the preset limit held back is unjudged in this run, not failed
gating = EVIDENCE[EVIDENCE["gating"] & (EVIDENCE["verdict"] != "not_rendered")]
UNJUDGED = EVIDENCE[EVIDENCE["gating"] & (EVIDENCE["verdict"] == "not_rendered")]
ACCEPTANCE = pd.DataFrame([
    {"id": "LD-01", "criterion": "the candidate composes, repairs and fixes cleanly", "detected": f"codes={CANDIDATE.exit_codes} bound={CANDIDATE.compose['verification']['bound_fraction']} unresolved_pairs={CANDIDATE.fixes.get('pairs_unresolved', 0)}", "passed": CANDIDATE.clean},
    {"id": "LD-02", "criterion": "every preset renders every rig view, close-up and plate", "detected": f"{int((CAPTURE_TABLE['status'] == 'MEASURED').sum())}/{len(CAPTURE_TABLE)} presets, views={CAPTURE_TABLE['views'].tolist()}", "passed": CAPTURES_OK and all(v == len(VIEW_NAMES) + 1 for v in CAPTURE_TABLE["views"])},
    {"id": "LD-03", "criterion": "every plate is measured unclipped", "detected": f"clipped={PLATE_TABLE['clipped_fraction'].round(4).tolist()}", "passed": bool(PLATE_TABLE["passed"].all())},
    {"id": "LD-04", "criterion": "every optical face is the surface seen in its declared views", "detected": f"{int(VISIBILITY['passed'].sum())}/{len(VISIBILITY)} min_share={VISIBILITY['share'].min():.4f}", "passed": bool(VISIBILITY["passed"].all())},
    {"id": "LD-05", "criterion": "every gating crop's families agree in colour with the photograph, and every black family sits within the ratio of its photographed floor", "detected": f"{int((gating['verdict'] == 'consistent').sum())}/{len(gating)} consistent, {len(UNJUDGED)} unjudged under the preset limit; failing {gating[gating['verdict'] != 'consistent'][['crop', 'family']].values.tolist()}; floors {int(FLOOR_TABLE['passed'].sum())}/{len(FLOOR_TABLE)} within {FLOOR_RATIO_MAX}x, failing {FLOOR_TABLE[~FLOOR_TABLE['passed']][['family', 'declared', 'photo_floor']].round(4).values.tolist()}", "passed": bool(len(gating) and (gating["verdict"] == "consistent").all() and FLOOR_TABLE["passed"].all())},
    {"id": "LD-06", "criterion": "every view shows its subject under at least one preset", "detected": f"never lit={NEVER_LIT or 'none'}; dark frames {int((~BLANK['passed']).sum())}/{len(BLANK)}", "passed": not NEVER_LIT},
    {"id": "LD-07", "criterion": "no separated pair fights for depth", "detected": f"measured={len(ZFIGHT)} worst={float(ZFIGHT['island_fraction'].max()) if len(ZFIGHT) else 0.0:.4f}", "passed": bool(ZFIGHT["passed"].all()) if len(ZFIGHT) else True},
    {"id": "LD-08", "criterion": "contact sheets, crop proof and photo comparison published", "detected": f"figures={len(FIGURES)}", "passed": all(Path(p).is_file() for p in FIGURES.values()) and all(f"sheet_{n}" in FIGURES for n in SCENES)},
])
display(ACCEPTANCE)
ACCEPTANCE_PATH = RUN.dir("reports") / "acceptance.csv"
ACCEPTANCE.to_csv(ACCEPTANCE_PATH, index=False)
RUN.register(ACCEPTANCE_PATH, role="report")
print(f"[ACCEPTANCE] passed={int(ACCEPTANCE['passed'].sum())}/{len(ACCEPTANCE)} " + " ".join(f"{r.id}={'pass' if r.passed else 'FAIL'}" for r in ACCEPTANCE.itertuples()))

# %% [markdown]
# ### 8.2 Compute Used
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
# ### 8.3 Close-Out
#
# What the look-dev review measured and where the candidate, the preset scenes, the renders, the sheets and the tables live. A green run means the pictures passed the automatic checks; the release chain still waits for a person to approve the contact sheets.

# %%
# close the run with the verdict and the artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
GREEN = bool(ACCEPTANCE["passed"].all())
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "target": TARGET,
    "release": RELEASE_NAME,
    "candidate": str(CANDIDATE.path),
    "candidate_layers": [str(p) for p in CANDIDATE.layers],
    "scenes": {name: str(path) for name, path in SCENES.items()},
    "exposure": EXPOSURES.to_dict(orient="records"),
    "plates": PLATE_TABLE[["preset", "rgb", "clipped_fraction", "passed"]].to_dict(orient="records"),
    "optical_visibility": VISIBILITY[["preset", "view", "class", "share", "dominant_class", "passed"]].to_dict(orient="records"),
    "colour_evidence": EVIDENCE[["crop", "family", "gating", "presets", "verdict", "reason"]].to_dict(orient="records"),
    "evidence_presets": sorted(EVIDENCE_PRESET_SET),
    "black_floors": FLOOR_TABLE.to_dict(orient="records"),
    "dark_frames": int((~BLANK["passed"]).sum()),
    "never_lit_views": NEVER_LIT,
    "zfight_worst": float(ZFIGHT["island_fraction"].max()) if len(ZFIGHT) else 0.0,
    "figures": FIGURES,
    "acceptance": ACCEPTANCE[["id", "passed"]].to_dict(orient="records"),
    "acceptance_passed": int(ACCEPTANCE["passed"].sum()),
    "acceptance_total": len(ACCEPTANCE),
    "green": GREEN,
    "acceptance_green": GREEN,
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent",
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([{k: v for k, v in SUMMARY.items() if k in ("run_id", "target", "release", "candidate", "dark_frames", "zfight_worst", "acceptance_passed", "acceptance_total", "green", "elapsed_s")}]).T.rename(columns={0: "value"}))
print(f"[CLOSE] target={TARGET} release={RELEASE_NAME} acceptance={SUMMARY['acceptance_passed']}/{SUMMARY['acceptance_total']} sheets={[Path(FIGURES[f'sheet_{n}']).name for n in SCENES]} summary={SUMMARY_PATH}")
print(f"[{EXPERIMENT} done] status=MEASURED green={GREEN} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
