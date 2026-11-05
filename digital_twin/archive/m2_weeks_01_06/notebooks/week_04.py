# %% [markdown]
# # Week 4: Labels Land, Sunshield Layers, Render Validation Online
#
# Digital Twin, Phase 2, week 4, covering Monday August 17 to Sunday August 23, with G1-03 due Friday August 21.
#
# Week 3 closed the segment gap and left eight contract fields open. Week 4 closes seven of them: the five sunshield layers separate as independent labelled meshes, and the bus, ISIM, antenna and star tracker subtrees are assembled from a declared geometric specification. Labels v1 then lands on that rebuilt hierarchy, which is what makes the label-coverage floor enforceable for the first time, and the coverage is scored on the masks the renderer actually produces rather than on an attribute the renderer never reads.
#
# Three tasks run alongside. G1-05 authors the MLI foil and truss composite from the remaining measured aluminium tables. G1-06 adds the label-coverage check to the validator and stands up the render-validate stage under a calibrated exposure. G1-17 assembles the fidelity-versus-compute curve from the week 3 sweep. On top of the image-space curve, NVIDIA Warp mesh queries on the allocation device measure the geometry directly: chamfer distance and F-score at physical tolerances across the raw import, the rebuilt candidate and every LOD rung.
#
# The render-validate stage is the largest GPU ask in the phase: twelve path-traced views at 1080p or higher. It runs as a container job step inside this notebook's allocation, and where the budget cannot carry it the stage blocks with the deficit rather than dropping resolution or views.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Parameters](#1-setup--parameters)
# - [2. Subtree Assembly](#2-subtree-assembly)
# - [3. Labels V1](#3-labels-v1)
# - [4. MLI & Truss Materials](#4-mli--truss-materials)
# - [5. Composition & Label Coverage](#5-composition--label-coverage)
# - [6. Render Validation](#6-render-validation)
# - [7. LOD Curve](#7-lod-curve)
# - [8. GPU Geometry Metrics](#8-gpu-geometry-metrics)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Parameters
#
# ### 1.1 Imports, Allocation & Baseline

# %%
# imports
import json
import platform
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display
from pxr import Sdf, Usd, UsdGeom, UsdShade

from dtlib import (
    acceptance,
    allocation,
    cache,
    config,
    figures,
    geometry_metrics,
    materials,
    mlflow_run,
    montage,
    perf,
    renders,
    renderstage,
    report,
    run,
    scene,
    spectral,
    telemetry,
)
from programs import contract_rules, scene_compose, subtree_assemble, validation_sun

NOTEBOOK_STARTED = time.perf_counter()
WEEK = "week_04"
TEAM_ROOT = Path("/data/groups/digital_twin")
GRANTED = allocation.detect()
SHARD_ENV = allocation.read_shard_env()
PLAN = run.assert_plan_baseline(TEAM_ROOT / "plans" / "plan_revision.json")
SEEDED = run.seed_everything()
report.defined("ENV", week=WEEK, python=platform.python_version(), usd=".".join(str(p) for p in Usd.GetVersion()), plan_revision=PLAN["revision"], seed=run.PROJECT_SEED, allocation=GRANTED.source, budget_mib=GRANTED.budget_mib)

# %% [markdown]
# ### 1.2 Parameters

# %%
# resolve every parameter, then freeze the registry
K = config.Registry(WEEK, TEAM_ROOT / "config" / f"{WEEK}.yaml")
RUNS_ROOT = K("RUNS_ROOT", TEAM_ROOT / "runs", config.as_path)
MLFLOW_TASK_ID = K("MLFLOW_TASK_ID", "G1-03")
DATA_ROOT = K("DATA_ROOT", "/data/shared/raw", config.as_path)
INTERFACE_DIR = K("INTERFACE_DIR", TEAM_ROOT / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", TEAM_ROOT / "interface_test", config.as_path), note="test mode reads and publishes its own tree so a pre-check can never overwrite the live interface")
RAW_INTERFACE_DIR = K("RAW_INTERFACE_DIR", INTERFACE_DIR / "raw_import_model_a", config.as_path)
MODEL_A_STAGE = K("MODEL_A_STAGE", DATA_ROOT / "jwst_geometry/model_a/nasa-jwst-model-a.usdc", config.as_path)
OPTICAL_CONSTANTS_DIR = K("OPTICAL_CONSTANTS_DIR", DATA_ROOT / "env_lighting/optical_constants", config.as_path)
SUBTREE_SPEC = K("SUBTREE_SPEC", TEAM_ROOT / "config" / "subtree_spec.yaml", config.as_path)
SHADING_NETWORK_JSON = K("SHADING_NETWORK_JSON", DATA_ROOT / "jwst_geometry/model_a/shading_network_model_a.json", config.as_path)
RESIDUAL_FRACTION_CEILING = K("RESIDUAL_FRACTION_CEILING", 0.05, float, units="fraction", note="largest share of measured meshes the residual component may hold")

SUNSHIELD_LAYERS = K("SUNSHIELD_LAYERS", 5, int, units="prims")
PRIMARY_MIRROR_SEGMENTS = K("PRIMARY_MIRROR_SEGMENTS", 18, int, units="prims")
LABEL_COVERAGE_FLOOR = K("LABEL_COVERAGE_FLOOR", 1.0, float, units="fraction")
LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")
MEASURED_ROOT = K("MEASURED_ROOT", "/World/Looks/MeasuredMaterials")
LABEL_INSTANCE = K("LABEL_INSTANCE", "class")
GROUP2_LABEL_ATTRIBUTE = K("GROUP2_LABEL_ATTRIBUTE", "semanticClass")
COMPOSE_MIN_BOUND_FRACTION = K("COMPOSE_MIN_BOUND_FRACTION", 1.0, float, units="fraction")
REQUIRE_SEMANTIC_CLASSES = K("REQUIRE_SEMANTIC_CLASSES", 2, int, units="classes")
MAX_UNLABELLED_FRACTION = K("MAX_UNLABELLED_FRACTION", 0.01, float, units="fraction")

MLI_ALUMINIUM_TABLE = K("MLI_ALUMINIUM_TABLE", "Al_McPeak")
TRUSS_ALUMINIUM_TABLE = K("TRUSS_ALUMINIUM_TABLE", "Al_Mathewson")
MATERIAL_REFERENCE_WAVELENGTH_NM = K("MATERIAL_REFERENCE_WAVELENGTH_NM", 550.0, float, units="nm")
MLI_ROUGHNESS = K("MLI_ROUGHNESS", 0.35, float)
TRUSS_ROUGHNESS = K("TRUSS_ROUGHNESS", 0.55, float)
TEAM_DATA_DIR = K("TEAM_DATA_DIR", TEAM_ROOT / "data", config.as_path)
CIE_CMF_URL = K("CIE_CMF_URL", "https://files.cie.co.at/CIE_xyz_1931_2deg.csv")
CIE_ILLUMINANT_URL = K("CIE_ILLUMINANT_URL", "https://files.cie.co.at/CIE_std_illum_D65.csv")
FIGURE_BAND_NM_LOW = K("FIGURE_BAND_NM_LOW", 380.0, float, units="nm")
FIGURE_BAND_NM_HIGH = K("FIGURE_BAND_NM_HIGH", 780.0, float, units="nm")

CAMERA_RIG_VIEWS = K("CAMERA_RIG_VIEWS", INTERFACE_DIR / "camera_rig_v1.json", config.as_path)
RENDER_VALIDATE_VIEW_NAMES = K("RENDER_VALIDATE_VIEW_NAMES", "", config.as_str_list, test=K("RENDER_VALIDATE_VIEW_NAMES_TEST", "mirror_face_on,sunshield_top,three_quarter_upper", config.as_str_list), note="empty renders every rig view")
RENDER_VALIDATE_WIDTH = K("RENDER_VALIDATE_WIDTH", 1920, int, units="px")
RENDER_VALIDATE_HEIGHT = K("RENDER_VALIDATE_HEIGHT", 1080, int, units="px")
RENDER_VALIDATE_TOTAL_SPP = K("RENDER_VALIDATE_TOTAL_SPP", 128, int, units="samples")
RENDER_VALIDATE_TIMEOUT_S = K("RENDER_VALIDATE_TIMEOUT_S", 7200.0, float, units="s")
RENDER_VALIDATE_REQUIRED_MIB = K("RENDER_VALIDATE_REQUIRED_MIB", 11602, int, units="MiB")
RENDER_EXPOSURE_CALIBRATION_VIEW = K("RENDER_EXPOSURE_CALIBRATION_VIEW", "three_quarter_upper")
RENDER_EXPOSURE_SCOPE = K("RENDER_EXPOSURE_SCOPE", "view", note="exposure ladder scope for the validation set; view calibrates each camera separately, set carries one calibrated time to every view")
RENDER_SUN_AZIMUTH_OFFSET_DEG = K("RENDER_SUN_AZIMUTH_OFFSET_DEG", 30.0, float, units="deg", note="validation sun azimuth offset from each camera direction; nonzero keeps shading form-revealing and steers the mirror's specular lobe off the lens")
RENDER_SUN_ELEVATION_OFFSET_DEG = K("RENDER_SUN_ELEVATION_OFFSET_DEG", 15.0, float, units="deg", note="validation sun elevation offset from each camera direction")
RENDER_SUN_ELEVATION_LIMIT_DEG = K("RENDER_SUN_ELEVATION_LIMIT_DEG", 85.0, float, units="deg", note="ceiling on the validation sun elevation magnitude, keeping the direction off the spherical parameterisation pole")
RENDER_VARIANT_SETTLE_UPDATES = K("RENDER_VARIANT_SETTLE_UPDATES", 8, int, units="updates", note="app updates after each validationSun switch so composition and the RTX scene settle before posing")
NSYS_STAGE = K("NSYS_STAGE", "validation_set", note="capture stage wrapped in an in-container Nsight Systems profile; empty disables profiling")
NSYS_STATS_REPORTS = K("NSYS_STATS_REPORTS", "nvtx_pushpop_sum,cuda_api_sum,osrt_sum", config.as_str_list, note="nsys stats reports exported to CSV beside the profile; the renderer works the GPU through Vulkan so CUPTI kernel reports stay empty")
LOD_DETECT_RATIO = K("LOD_DETECT_RATIO", 3.0, float, units="ratio")
LOD_FIDELITY_THRESHOLD = K("LOD_FIDELITY_THRESHOLD", 0.02, float, units="fraction")
GEOMETRY_METRICS_SAMPLES = K("GEOMETRY_METRICS_SAMPLES", 200000, int, units="points", test=K("GEOMETRY_METRICS_SAMPLES_TEST", 20000, int, units="points"))
GEOMETRY_TOLERANCES_M = K("GEOMETRY_TOLERANCES_M", "0.005,0.02,0.05", config.as_float_list, units="m")
GEOMETRY_MAX_DISTANCE_FACTOR = K("GEOMETRY_MAX_DISTANCE_FACTOR", 4.0, float, units="ratio")
GEOMETRY_METRICS_REQUIRED_MIB = K("GEOMETRY_METRICS_REQUIRED_MIB", 2048, int, units="MiB")
GEOMETRY_CHAMFER_CEILING_M = K("GEOMETRY_CHAMFER_CEILING_M", 0.02, float, units="m")

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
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
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
CACHE_ROOT = K("CACHE_ROOT", RUNS_ROOT / "_cache", config.as_path)
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
CACHE_REFRESH = K("CACHE_REFRESH", False, config.as_bool)

CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z", valid="X|Y|Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")

CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this week maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", week=WEEK, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16], floors_checked=len(FLOOR_CHECKS))

# %% [markdown]
# ### 1.3 Run Directory & Inherited Interface

# %%
# open the run tree and read what weeks 2 and 3 published
RUN = run.Run.open(WEEK, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("usd", "interface", "renders", "docs"), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = PLAN["sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
ACCEPT = acceptance.Sheet(WEEK)
TRACKER = mlflow_run.Tracker.open(MLFLOW_TASK_ID, tags={"week": WEEK, "run_id": RUN.run_id, "run_mode": K.run_mode})
CACHE = cache.Cache(CACHE_ROOT, enabled=CACHE_ENABLED, refresh=CACHE_REFRESH)
UPSTREAM_MODES = ("test", "full") if K.run_mode == "test" else ("full",)

CONTRACT_V1 = INTERFACE_DIR / "scene_contract_v1.yaml"
SEGMENT_OVERLAY = INTERFACE_DIR / "primary_mirror_segments.usda"
PUBLISHED_LIBRARY = INTERFACE_DIR / "material_library_model_a.usda"
INHERITED_LAYERS = [SEGMENT_OVERLAY, INTERFACE_DIR / "semantics_and_zones.usda", INTERFACE_DIR / "environment_epoch.usda", PUBLISHED_LIBRARY, INTERFACE_DIR / "measured_materials_v1.usda"]
for required in (CONTRACT_V1, CAMERA_RIG_VIEWS, *INHERITED_LAYERS):
    if not required.exists():
        raise FileNotFoundError(f"week 4 needs {required.name} published at {INTERFACE_DIR}; run weeks 1 through 3 first")
CONTRACT = yaml.safe_load(CONTRACT_V1.read_text(encoding="utf-8"))
SPEC_DOCUMENT = yaml.safe_load(SUBTREE_SPEC.read_text(encoding="utf-8"))
EXCLUDE_SOURCE_PATHS = [entry["path"] if isinstance(entry, dict) else str(entry) for entry in SPEC_DOCUMENT.get("exclude_source_paths", [])]
display(pd.DataFrame([{"artifact": p.name, "bytes": p.stat().st_size, "sha256": run.sha256_file(p)[:16]} for p in (CONTRACT_V1, *INHERITED_LAYERS)]))
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, contract=CONTRACT_V1.name, contract_components=len(CONTRACT["components"]), excluded_source_paths=len(EXCLUDE_SOURCE_PATHS), cache=CACHE_ROOT, mlflow=TRACKER.reason)

# %% [markdown]
# ## 2. Subtree Assembly
#
# ### 2.1 Assembling The Remaining Components
#
# The components come from one declared specification with two evidence channels. The primary channel is the recovered Maya shading network from week 1: a shading group is authoring-time component identity assigned by the modeller, and its material name joins each group to the meshes that bind it in the delivered stage. The secondary channel is geometry in the observatory frame: position, size, flatness and face count, used where a claim needs a bound the network alone cannot give, such as separating the five full membranes from their rolled edges. Rule order is claim order, so the most specific ownership claims first and no mesh lands in two components. The export artifacts the specification excludes, a default cube, a light, a camera and a dome light that came with the export, are never claimed and never rendered.
#
# The last rule is the residual: every mesh no named component claimed. With the network as the ownership signal, only meshes outside the recovered network, bound to the exporter's default material, may land there, and the specification caps that share at a declared ceiling. The ceiling is the decomposition target the contract now gates on.
#
# The frame matters here. Week 2 measured the delivered export's z centres, which put the origin at the sunshield end rather than at the optics. The geometric bounds are written against that measurement rather than against an assumption about which end is down.

# %%
# assemble the component subtrees from the declared geometric specification
TEL.set_phase("subtree_assembly")
stage = report.start("SUBTREES", spec=SUBTREE_SPEC.name, network=SHADING_NETWORK_JSON.name, stage=MODEL_A_STAGE.name, sunshield_floor=SUNSHIELD_LAYERS, residual_ceiling=RESIDUAL_FRACTION_CEILING, excluded=len(EXCLUDE_SOURCE_PATHS))
SUBTREE_OVERLAY = RUN.dir("usd") / "component_subtrees.usda"
SUBTREE_REPORT = RUN.dir("reports") / "subtree_assembly.json"

# The segment overlay already claimed the mirror meshes, so they are excluded from every subtree rule; the claims are read off the published overlay.
segment_stage = Usd.Stage.Open(str(SEGMENT_OVERLAY))
claimed_paths = sorted({str(p.GetAttribute("segment:sourcePath").Get()) for p in segment_stage.Traverse() if p.GetAttribute("segment:sourcePath") and p.GetAttribute("segment:sourcePath").Get()})
EXCLUDE_PATH = RUN.write_json(RUN.dir("reports") / "claimed_by_segments.json", claimed_paths, role="report")

subtree_code = subtree_assemble.main([
    "--stage", str(MODEL_A_STAGE),
    "--spec", str(SUBTREE_SPEC),
    "--out", str(SUBTREE_OVERLAY),
    "--report", str(SUBTREE_REPORT),
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
    "--label-instance", LABEL_INSTANCE,
    "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
    "--up-axis", CONTRACT_UP_AXIS,
    "--meters-per-unit", str(CONTRACT_METERS_PER_UNIT),
    "--exclude-paths", str(EXCLUDE_PATH),
    "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
    "--shading-network", str(SHADING_NETWORK_JSON),
])

SUBTREES = json.loads(SUBTREE_REPORT.read_text(encoding="utf-8"))
RUN.register(SUBTREE_OVERLAY, role="usd")
RUN.register(SUBTREE_REPORT, role="report")
SUBTREE_TABLE = pd.DataFrame([{k: v for k, v in c.items() if k not in ("members", "shading_groups")} for c in SUBTREES["components"]])
SUBTREE_TABLE["at_bar"] = SUBTREE_TABLE["selected"] >= SUBTREE_TABLE["required"]
CEILING_ROWS = SUBTREE_TABLE["max_fraction"].notna()
SUBTREE_TABLE.loc[CEILING_ROWS, "at_bar"] &= SUBTREE_TABLE.loc[CEILING_ROWS, "fraction"] <= SUBTREE_TABLE.loc[CEILING_ROWS, "max_fraction"]
display(SUBTREE_TABLE)

SUNSHIELD_SELECTED = int(SUBTREE_TABLE.loc[SUBTREE_TABLE["component"] == "sunshield_layers", "selected"].iloc[0])
SUNSHIELD_AT_BAR = SUNSHIELD_SELECTED == SUNSHIELD_LAYERS
RESIDUAL_ROW = SUBTREE_TABLE.loc[SUBTREE_TABLE["component"] == "residual_structure"].iloc[0]
RESIDUAL_FRACTION = float(RESIDUAL_ROW["fraction"])
RESIDUAL_AT_BAR = RESIDUAL_FRACTION <= RESIDUAL_FRACTION_CEILING
SUBTREES_AT_BAR = bool(SUBTREE_TABLE["at_bar"].all())
stage.done(
    "MEASURED" if SUBTREES_AT_BAR and RESIDUAL_AT_BAR else "FAILED",
    components=len(SUBTREE_TABLE),
    at_bar=int(SUBTREE_TABLE["at_bar"].sum()),
    sunshield=f"{SUNSHIELD_SELECTED}/{SUNSHIELD_LAYERS}",
    residual_fraction=f"{RESIDUAL_FRACTION:.4f} against ceiling {RESIDUAL_FRACTION_CEILING}",
    meshes_claimed=SUBTREES["claimed"],
    excluded_by_segments=len(claimed_paths),
    excluded_artifacts=SUBTREES.get("excluded_meshes", 0),
    exit_code=subtree_code,
)

# %% [markdown]
# ### 2.2 What The Rules Selected
#
# Three views: how many members each component claimed against its floor, where those members sit in the observatory frame, and what share of the measured meshes each component holds against the residual ceiling. The spatial view is what shows a rule selected the right region rather than merely the right count, and the share view is where the decomposition target is read directly.

# %%
# chart the selection per component and the spatial distribution of the claimed members
stage = report.start("SUBTREES FIGURE", components=len(SUBTREE_TABLE))
members = pd.DataFrame([{**m, "component": c["component"]} for c in SUBTREES["components"] for m in c["members"]])
fig, axes = plt.subplots(1, 3, figsize=(16, max(4.6, 0.34 * len(SUBTREE_TABLE))))

positions = np.arange(len(SUBTREE_TABLE))
axes[0].barh(positions - 0.2, SUBTREE_TABLE["required"], height=0.4, label="floor")
axes[0].barh(positions + 0.2, SUBTREE_TABLE["selected"], height=0.4, label="selected")
axes[0].set_yticks(positions)
axes[0].set_yticklabels(SUBTREE_TABLE["component"], fontsize=7)
axes[0].set_xscale("log")
axes[0].set_xlabel("prims (log)")
axes[0].set_title("Selection against the hierarchy floor")
axes[0].legend(fontsize=8)

if not members.empty:
    for name, group in members.groupby("component"):
        axes[1].scatter(group["radius_xy_m"], group["longest_m"], label=name, s=30, alpha=0.8)
    axes[1].set_xlabel("centroid radius in the observatory plane (m)")
    axes[1].set_ylabel("longest extent (m)")
    axes[1].set_yscale("log")
    axes[1].set_title("Where each rule selected")
    axes[1].legend(fontsize=5, ncol=2)

    axes[2].bar(SUBTREE_TABLE["component"], SUBTREE_TABLE["fraction"])
    axes[2].axhline(RESIDUAL_FRACTION_CEILING, color="#ff6b6b", linestyle="--", linewidth=1, label=f"residual ceiling {RESIDUAL_FRACTION_CEILING}")
    axes[2].set_ylabel("share of measured meshes")
    axes[2].set_title(f"{SUBTREES['claimed']} meshes claimed of {SUBTREES['meshes_measured']:,} measured")
    axes[2].tick_params(axis="x", rotation=60, labelsize=6)
    axes[2].legend(fontsize=7)

fig.suptitle(f"Component subtree assembly, {int(SUBTREE_TABLE['at_bar'].sum())}/{len(SUBTREE_TABLE)} components at their floor, residual {RESIDUAL_FRACTION:.4f} against ceiling {RESIDUAL_FRACTION_CEILING}")
figures.publish(
    fig,
    RUN.dir("figures") / "subtree_assembly.png",
    subject="members claimed per component against its floor, and where in the observatory frame each rule selected",
    sidecar={"run_id": RUN.run_id, "components": [{k: v for k, v in c.items() if k != "members"} for c in SUBTREES["components"]], "claimed": SUBTREES["claimed"], "measured": SUBTREES["meshes_measured"]},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", components=len(SUBTREE_TABLE), members=len(members), claimed=SUBTREES["claimed"])

# %% [markdown]
# ## 3. Labels V1
#
# ### 3.1 Promoting The Draft To V1
#
# The taxonomy has existed as a draft since week 1. It becomes v1 now because the hierarchy it labels finally exists: every class in it can be checked against a subtree that is present, and every class carries a stable integer id that a mask consumer indexes. Promoting it earlier would have frozen a vocabulary against geometry nobody had seen.

# %%
# promote the taxonomy draft to v1 against the assembled hierarchy
TEL.set_phase("labels_v1")
stage = report.start("LABELS", draft=(INTERFACE_DIR / "semantic_labels_v1_draft.json").name)
DRAFT = json.loads((INTERFACE_DIR / "semantic_labels_v1_draft.json").read_text(encoding="utf-8"))
assembled_classes = {c["semantic_class"] for c in SUBTREES["components"]} | {"primary_mirror_segment"}
zone_classes = set(DRAFT["zone_classes"])

LABELS = pd.DataFrame([
    {"class": name, "id": spec["id"], "subtree": spec["subtree"], "group2_mask": spec["group2_mask"], "present_in_hierarchy": name in assembled_classes}
    for name, spec in DRAFT["classes"].items()
])
display(LABELS)
if LABELS["id"].duplicated().any() or (LABELS["id"] == DRAFT["background_id"]).any():
    raise ValueError("semantic class ids must be unique and must not reuse the background id")

PRESENT_CLASSES = int(LABELS["present_in_hierarchy"].sum())
LABELS_V1 = {
    "schema_version": "semantic_labels_v1",
    "frozen_by_run": RUN.run_id,
    "change_control": "a change after the September 4 freeze is a versioned interface change announced at the all-hands",
    "background_id": DRAFT["background_id"],
    "label_attribute": CONTRACT_LABEL_ATTRIBUTE,
    "renderer_schema": f"UsdSemantics LabelsAPI instance {LABEL_INSTANCE} (semantics:labels:{LABEL_INSTANCE}) authored beside the label attribute; the {GROUP2_LABEL_ATTRIBUTE} token carries the same value for the Benchmark generator",
    "group2_mapping": {"rule": "group2_mask is the mask family the Benchmark schema consumes; ids here are v1 ids and are never reused once published"},
    "classes": DRAFT["classes"],
    "zone_classes": DRAFT["zone_classes"],
    "classes_present_in_hierarchy": PRESENT_CLASSES,
    "classes_total": len(LABELS),
}
LABELS_PATH = RUN.write_json(RUN.dir("interface") / "semantic_labels_v1.json", LABELS_V1, role="interface")
CLASS_IDS = {name: int(spec["id"]) for name, spec in DRAFT["classes"].items()}
stage.done("MEASURED", classes=len(LABELS), present_in_hierarchy=PRESENT_CLASSES, zone_classes=len(zone_classes), ids=len(CLASS_IDS), path=LABELS_PATH.name)

# %% [markdown]
# ## 4. MLI & Truss Materials
#
# ### 4.1 Authoring From The Remaining Aluminium Tables
#
# Week 3 authored the gold mirror and aluminised kapton. This week adds the MLI foil and the truss composite, both aluminium, from the two remaining measured tables, each integrated against the cached CIE data to a linear colour and authored as an MDL surface with a UsdPreviewSurface fallback under the same materialModel variant set. The roughness is a parameter rather than derived, because roughness is a surface finish rather than an optical constant, and week 6 tunes it against reference imagery.
#
# One of the two tables starts inside the visible band, which week 1 recorded as a gap. It is used deliberately for the truss, whose appearance matters least, and the gap is carried onto the material so a later reader knows the reflectance is extrapolated at the blue end.

# %%
# author the MLI foil and truss composite as MDL surfaces from the measured aluminium tables
TEL.set_phase("mli_and_truss_materials")
stage = report.start("MATERIALS", mli_table=MLI_ALUMINIUM_TABLE, truss_table=TRUSS_ALUMINIUM_TABLE, reference_nm=MATERIAL_REFERENCE_WAVELENGTH_NM, root=MEASURED_ROOT)

CIE_DIR = TEAM_DATA_DIR / "cie"
CMF_ENTRY = spectral.fetch(CIE_CMF_URL, CIE_DIR / Path(CIE_CMF_URL).name, CIE_DIR / "manifest.json")
ILLUMINANT_ENTRY = spectral.fetch(CIE_ILLUMINANT_URL, CIE_DIR / Path(CIE_ILLUMINANT_URL).name, CIE_DIR / "manifest.json")
CMF = spectral.load_cmf(CIE_DIR / Path(CIE_CMF_URL).name)
ILLUMINANT = spectral.load_illuminant(CIE_DIR / Path(CIE_ILLUMINANT_URL).name)

MLI_LAYER = RUN.dir("usd") / "mli_and_truss_v1.usda"
mat_stage = Usd.Stage.CreateNew(str(MLI_LAYER))
UsdGeom.SetStageUpAxis(mat_stage, CONTRACT_UP_AXIS)
UsdGeom.SetStageMetersPerUnit(mat_stage, CONTRACT_METERS_PER_UNIT)
mat_world = UsdGeom.Xform.Define(mat_stage, "/World")
mat_stage.SetDefaultPrim(mat_world.GetPrim())
UsdGeom.Scope.Define(mat_stage, str(Path(MEASURED_ROOT).parent))
UsdGeom.Scope.Define(mat_stage, MEASURED_ROOT)

SPECS = (
    ("mli_foil", MLI_ALUMINIUM_TABLE, MLI_ROUGHNESS, "thermal_blanket"),
    ("truss_composite", TRUSS_ALUMINIUM_TABLE, TRUSS_ROUGHNESS, "secondary_support_strut"),
)
NK_TABLES = {name: spectral.read_nk(OPTICAL_CONSTANTS_DIR / f"{table}.yml") for name, table, _, _ in SPECS}
material_rows = []
for index, (material_name, table_name, roughness, semantic_class) in enumerate(SPECS, start=1):
    table = NK_TABLES[material_name]
    colour = spectral.reflectance_to_linear_rgb(table, CMF, ILLUMINANT)
    reflect = spectral.reflectance_at(table, MATERIAL_REFERENCE_WAVELENGTH_NM)
    extrapolated = colour["extrapolated_fraction"] > 0.0
    rgb = colour["rgb_linear"]
    material = materials.author_material(
        mat_stage,
        f"{MEASURED_ROOT}/{material_name}",
        mdl_module="OmniPBR.mdl",
        mdl_identifier="OmniPBR",
        mdl_inputs=[
            ("diffuse_color_constant", Sdf.ValueTypeNames.Color3f, rgb),
            ("metallic_constant", Sdf.ValueTypeNames.Float, 1.0),
            ("reflection_roughness_constant", Sdf.ValueTypeNames.Float, float(roughness)),
        ],
        preview_color=rgb,
        preview_roughness=float(roughness),
        preview_metallic=1.0,
    )
    prim = material.GetPrim()
    prim.CreateAttribute("material:opticalConstantsTable", Sdf.ValueTypeNames.String).Set(table_name)
    prim.CreateAttribute("material:derivedReflectance", Sdf.ValueTypeNames.Float).Set(float(reflect))
    prim.CreateAttribute("material:roughnessIsConfigured", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute("material:tableSpansReferenceBand", Sdf.ValueTypeNames.Bool).Set(not extrapolated)
    prim.CreateAttribute("material:appliesToClass", Sdf.ValueTypeNames.String).Set(semantic_class)
    prim.CreateAttribute("material:cieLinearRgb", Sdf.ValueTypeNames.Color3f).Set(tuple(rgb))
    prim.CreateAttribute("material:cieIlluminant", Sdf.ValueTypeNames.String).Set(Path(CIE_ILLUMINANT_URL).stem)
    prim.CreateAttribute("material:mdlModule", Sdf.ValueTypeNames.String).Set("OmniPBR.mdl")
    prim.CreateAttribute("material:configuredRoughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    material_rows.append(
        {
            "material": material_name,
            "table": table_name,
            "reflectance": reflect,
            "rgb_linear": tuple(round(v, 4) for v in rgb),
            "roughness_configured": roughness,
            "table_span_um": f"{table['wavelength_um'].min():.3f}-{table['wavelength_um'].max():.3f}",
            "band_extrapolated": extrapolated,
            "extrapolated_fraction": round(colour["extrapolated_fraction"], 4),
            "applies_to": semantic_class,
        }
    )
    stage.step(material=index, of=len(SPECS), name=material_name, table=table_name, mdl="OmniPBR", rgb=tuple(round(v, 4) for v in rgb), reflectance=reflect, extrapolated=extrapolated)

mat_stage.GetRootLayer().Save()
RUN.register(MLI_LAYER, role="usd")
MATERIALS = pd.DataFrame(material_rows)
display(MATERIALS)
MATERIAL_LIBRARY_SIZE = 2 + len(MATERIALS)
stage.done("MEASURED", materials=len(MATERIALS), library_total=MATERIAL_LIBRARY_SIZE, layer=MLI_LAYER.name, extrapolated=int(MATERIALS["band_extrapolated"].sum()))

# %% [markdown]
# ### 4.2 The Material Library So Far
#
# Four measured materials now exist across weeks 3 and 4. Plot their reflectance against the band so the family is comparable at a glance, which is what a reviewer needs to judge whether the sunshield will read as brighter than the truss.

# %%
# chart the reflectance of the whole measured material family
stage = report.start("MATERIALS FIGURE", materials=len(MATERIALS))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
grid_nm = np.linspace(FIGURE_BAND_NM_LOW, FIGURE_BAND_NM_HIGH, 240)
for material_name, table_name, _, _ in SPECS:
    axes[0].plot(grid_nm, spectral.reflectance_curve(NK_TABLES[material_name], grid_nm), label=f"{material_name} ({table_name})")
axes[0].axvline(MATERIAL_REFERENCE_WAVELENGTH_NM, linestyle="--", color="#e5c07b", label=f"reference {MATERIAL_REFERENCE_WAVELENGTH_NM:.0f} nm")
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("normal-incidence reflectance")
axes[0].set_title("Reflectance from the measured aluminium tables")
axes[0].legend(fontsize=7)

axes[1].bar(MATERIALS["material"], MATERIALS["reflectance"], label="derived reflectance")
axes[1].plot(MATERIALS["material"], MATERIALS["roughness_configured"], marker="o", linestyle="none", color="#e5c07b", label="configured roughness")
axes[1].set_ylim(0, 1)
axes[1].set_title("Derived reflectance against configured roughness")
axes[1].legend(fontsize=8)
fig.suptitle("MLI foil and truss composite added to the measured material library")
figures.publish(
    fig,
    RUN.dir("figures") / "mli_truss_materials.png",
    subject="reflectance derived from the measured aluminium tables against the roughness configured for each surface",
    sidecar={"run_id": RUN.run_id, "materials": MATERIALS.to_dict(orient="records"), "reference_nm": MATERIAL_REFERENCE_WAVELENGTH_NM},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", materials=len(MATERIALS), brightest=MATERIALS.loc[MATERIALS["reflectance"].idxmax(), "material"])

# %% [markdown]
# ## 5. Composition & Label Coverage
#
# ### 5.1 Composing The Full Hierarchy
#
# Compose the full hierarchy the way every later week composes it: the delivered geometry under one prim, the rebuild overlays on top, and the composition layer that switches every claimed source copy off at its composed path, binds every rebuilt mesh to the measured material for its class or the textured library by source name, and writes every label in the form the renderer reads. The layer is verified on the composed result before the contract is scored against it.

# %%
# compose the full hierarchy, author the composition layer, and verify what it produced
TEL.set_phase("composition_and_label_coverage")
stage = report.start("COMPOSE", overlays=2, library_root=LIBRARY_ROOT, min_bound=COMPOSE_MIN_BOUND_FRACTION, excluded=len(EXCLUDE_SOURCE_PATHS))
SCENE_V11 = RUN.dir("usd") / "scene_v1_1_candidate.usda"
COMPOSE_LAYER = RUN.dir("usd") / "scene_compose_v1.usda"
COMPOSE_REPORT = RUN.dir("reports") / "scene_compose.json"
CANDIDATE_SUBLAYERS = [SEGMENT_OVERLAY, SUBTREE_OVERLAY, INTERFACE_DIR / "semantics_and_zones.usda", INTERFACE_DIR / "environment_epoch.usda", PUBLISHED_LIBRARY, INTERFACE_DIR / "measured_materials_v1.usda", MLI_LAYER]
scene.compose_root(SCENE_V11, source=MODEL_A_STAGE, sublayers=CANDIDATE_SUBLAYERS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
compose_code = scene_compose.main([
    "--scene", str(SCENE_V11),
    "--source", str(MODEL_A_STAGE),
    "--overlay", str(SEGMENT_OVERLAY),
    "--overlay", str(SUBTREE_OVERLAY),
    "--label-attribute", CONTRACT_LABEL_ATTRIBUTE,
    "--label-instance", LABEL_INSTANCE,
    "--group2-attribute", GROUP2_LABEL_ATTRIBUTE,
    "--material-library-root", LIBRARY_ROOT,
    "--measured-material-layer", str(INTERFACE_DIR / "measured_materials_v1.usda"),
    "--measured-material-layer", str(MLI_LAYER),
    "--exclude-source-paths", ",".join(EXCLUDE_SOURCE_PATHS),
    "--out", str(COMPOSE_LAYER),
    "--report", str(COMPOSE_REPORT),
    "--min-bound-fraction", str(COMPOSE_MIN_BOUND_FRACTION),
])
COMPOSE = json.loads(COMPOSE_REPORT.read_text(encoding="utf-8"))
RUN.register(COMPOSE_LAYER, role="usd")
RUN.register(COMPOSE_REPORT, role="report")
scene.compose_root(SCENE_V11, source=MODEL_A_STAGE, sublayers=[COMPOSE_LAYER, *CANDIDATE_SUBLAYERS], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
RUN.register(SCENE_V11, role="usd")
# The stage handle is held in a name: a temporary would be freed mid-traversal and expire the range.
composed = Usd.Stage.Open(str(SCENE_V11))
ACTIVE_MESHES = sum(1 for p in composed.Traverse() if UsdGeom.Mesh(p))
COMPOSE_AT_BAR = compose_code == 0 and COMPOSE["passed"] and COMPOSE["verification"]["source_copies_active"] == 0
display(pd.DataFrame([{"kind": kind, "meshes": count} for kind, count in COMPOSE["verification"]["bound_by_kind"].items()]))
stage.done("MEASURED" if COMPOSE_AT_BAR else "FAILED", claims=COMPOSE["claims"], deactivated=COMPOSE["deactivated_source_copies"], active_meshes=ACTIVE_MESHES, bound_fraction=COMPOSE["verification"]["bound_fraction"], labels_missing=COMPOSE["verification"]["labels_missing"], exit_code=compose_code)

# %% [markdown]
# ### 5.2 Scoring The Composed Hierarchy
#
# Score the composed hierarchy against contract v1. The label-coverage floor becomes enforceable this week, so the check runs for real, and the component gaps week 3 left should close.

# %%
# score the composed hierarchy against the frozen contract
stage = report.start("COVERAGE", contract=CONTRACT_V1.name, floor=LABEL_COVERAGE_FLOOR)
COVERAGE_REPORT = RUN.dir("reports") / "contract_v1_1_verdict.json"
coverage_code = contract_rules.main(["--stage", str(SCENE_V11), "--contract", str(CONTRACT_V1), "--out", str(COVERAGE_REPORT), "--allow-fail"])
VERDICT = json.loads(COVERAGE_REPORT.read_text(encoding="utf-8"))
RUN.register(COVERAGE_REPORT, role="report")
VERDICT_TABLE = pd.DataFrame(VERDICT["verdicts"])
display(VERDICT_TABLE[["field", "check", "passed", "expected", "measured"]])

COMPONENT_FIELDS = VERDICT_TABLE[VERDICT_TABLE["field"].str.startswith("component.")]
COMPONENTS_PASSING = int(COMPONENT_FIELDS["passed"].sum())
LABEL_ROW = VERDICT_TABLE[VERDICT_TABLE["field"] == "labels.coverage"]
LABEL_PASSES = bool(LABEL_ROW["passed"].all()) if not LABEL_ROW.empty else False
PER_CLASS = pd.DataFrame([{"class": name, "meshes": count} for name, count in COMPOSE["verification"]["per_class"].items()])
display(PER_CLASS)
stage.done("MEASURED", checks=VERDICT["checks"], failures=VERDICT["failures"], components_passing=f"{COMPONENTS_PASSING}/{len(COMPONENT_FIELDS)}", label_coverage_passes=LABEL_PASSES, classes_in_scene=len(PER_CLASS), exit_code=coverage_code)

# %% [markdown]
# ### 5.3 Gate Progress Across The Phase
#
# The gate's value is that it moves. Plot each field's verdict against week 3's, so the phase's progress is a measured trajectory rather than a claim that things are going well.

# %%
# chart this week's verdict against week 3's, field by field
stage = report.start("GATE FIGURE", checks=len(VERDICT_TABLE))
previous = json.loads(run.Run.latest(RUNS_ROOT, "week_03", "reports/contract_v1_verdict.json", modes=UPSTREAM_MODES).read_text(encoding="utf-8"))
was_failing = {v["field"] for v in previous.get("verdicts", []) if not v["passed"]}
now_failing = {v["field"] for v in VERDICT["verdicts"] if not v["passed"]}
CLOSED = sorted(was_failing - now_failing)
STILL_OPEN = sorted(now_failing)
REGRESSED = sorted(now_failing - was_failing)

fig, ax = plt.subplots(figsize=(11, max(3.0, 0.42 * len(VERDICT_TABLE))))
def verdict_colour(field: str, passed: bool) -> str:
    """Colour a contract field by whether it passes and whether this week changed it."""
    if passed:
        return figures.ACCENT if field in CLOSED else "#4da3ff"
    return "#ff6b6b" if field in REGRESSED else "#e5c07b"

colours = [verdict_colour(row["field"], row["passed"]) for _, row in VERDICT_TABLE.iterrows()]
ax.barh(VERDICT_TABLE["field"], [1] * len(VERDICT_TABLE), color=colours)
ax.set_xticks([])
ax.set_xlabel("green closed this week, blue already passing, amber still open, red regressed")
ax.set_title(f"Contract v1 against the v1.1 candidate, {len(CLOSED)} closed this week, {len(STILL_OPEN)} open, {len(REGRESSED)} regressed")
figures.publish(
    fig,
    RUN.dir("figures") / "gate_progress.png",
    subject="per-field contract verdict with the fields week 4 closed distinguished from those already passing, still open or regressed",
    sidecar={"run_id": RUN.run_id, "closed_this_week": CLOSED, "still_open": STILL_OPEN, "regressed": REGRESSED, "checks": VERDICT["checks"]},
    dpi=FIGURE_DPI,
)
NO_REGRESSION = not REGRESSED
stage.done("MEASURED", closed=len(CLOSED), still_open=len(STILL_OPEN), regressed=len(REGRESSED), no_regression=NO_REGRESSION)

# %% [markdown]
# ## 6. Render Validation
#
# ### 6.1 Budget, The Preset Set & Per-View Validation Lighting
#
# The render-validate stage produces the twelve-view set every release from here on must carry. The views are the canonical rig week 1 derived from the measured envelope and published to the interface tree, so this set is pixel-comparable with every other capture in the programme, and each render gets a sidecar carrying the settings that produced it, because the floor is that a render reproduces from its sidecar rather than from someone's memory of how it was made.
#
# The epoch environment carries one distant sun, so any single direction leaves the cameras on the anti-sun side staring at unlit geometry that no exposure can recover; the chain measured exactly that when the bus and lower three-quarter views returned zero subject radiance at every ladder point. Validation therefore authors a validationSun variant set beside the candidate, one variant per rig view, each swinging the same calibrated light toward that camera by a configured azimuth and elevation offset from the camera direction. The variant carries orientation only; the calibrated intensity, colour and angular diameter compose unchanged from the week 3 environment layer, and the candidate stage itself is untouched because the variants live in a separate layer composed by a wrapper stage.

# %%
# load the canonical rig views, author the per-view validationSun variant set beside the candidate, and assert the budget
TEL.set_phase("render_validation")
stage = report.start("RENDER VALIDATE", rig=CAMERA_RIG_VIEWS.name, views=",".join(RENDER_VALIDATE_VIEW_NAMES) or "all", px=f"{RENDER_VALIDATE_WIDTH}x{RENDER_VALIDATE_HEIGHT}", total_spp=RENDER_VALIDATE_TOTAL_SPP, required_mib=RENDER_VALIDATE_REQUIRED_MIB, sun_offsets_deg=f"az={RENDER_SUN_AZIMUTH_OFFSET_DEG},el={RENDER_SUN_ELEVATION_OFFSET_DEG}")
ENVELOPE = scene.envelope(composed)
ENVELOPE_RADIUS_M = float(ENVELOPE["radius_m"])
VIEWS = renderstage.rig_views(CAMERA_RIG_VIEWS, names=tuple(RENDER_VALIDATE_VIEW_NAMES))

VALIDATION_SUN_LAYER = RUN.dir("usd") / "validation_sun_v1.usda"
SCENE_VALIDATION = RUN.dir("usd") / "scene_v1_1_validation.usda"
VALIDATION_SUN_DIRECTIONS = validation_sun.author(
    VALIDATION_SUN_LAYER, VIEWS, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT,
    azimuth_offset_deg=RENDER_SUN_AZIMUTH_OFFSET_DEG, elevation_offset_deg=RENDER_SUN_ELEVATION_OFFSET_DEG,
    elevation_limit_deg=RENDER_SUN_ELEVATION_LIMIT_DEG, default_selection=RENDER_EXPOSURE_CALIBRATION_VIEW, step=stage.step,
)
RUN.register(VALIDATION_SUN_LAYER, role="usd")
validation_sun.wrap(SCENE_VALIDATION, [VALIDATION_SUN_LAYER, SCENE_V11], up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT)
RUN.register(SCENE_VALIDATION, role="usd")
VIEWS = [dict(view, variant={"set": "validationSun", "selection": view["name"]}) for view in VIEWS]
display(pd.DataFrame(VIEWS))

RENDER_BLOCKER = ""
try:
    allocation.require(GRANTED, RENDER_VALIDATE_REQUIRED_MIB, what=f"the {len(VIEWS)}-view validation set at {RENDER_VALIDATE_WIDTH}x{RENDER_VALIDATE_HEIGHT}")
except allocation.AllocationError as exc:
    RENDER_BLOCKER = str(exc)
RENDER_CAN_RUN = not RENDER_BLOCKER
stage.done("MEASURED" if RENDER_CAN_RUN else "BLOCKED", views=len(VIEWS), sun_variants=len(VALIDATION_SUN_DIRECTIONS), validation_scene=SCENE_VALIDATION.name, envelope_radius_m=ENVELOPE_RADIUS_M, can_run=RENDER_CAN_RUN, required_mib=RENDER_VALIDATE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, blocker=RENDER_BLOCKER or "none")

# %% [markdown]
# ### 6.2 Running The Set
#
# The capture runs as a container job step inside this allocation. The renderer switches each view's validationSun variant before posing, brackets the exposure per view under that view's sun, chooses the time inside the band, then renders the view with every annotator and keeps the renderer's own label map beside each mask; the sidecar records the variant selection and the chosen ladder alongside the settings. A finished set with unchanged inputs is reused from the cache and reported as such. Where the budget cannot carry it, the stage blocks with its deficit; it does not silently render three views at a lower resolution and call the floor met.

# %%
# run the validation render set as an in-allocation container step, or record why it could not run
stage = report.start("CAPTURE", views=len(VIEWS), mode="in-allocation job step", timeout_s=RENDER_VALIDATE_TIMEOUT_S, calibration_view=RENDER_EXPOSURE_CALIBRATION_VIEW, exposure_scope=RENDER_EXPOSURE_SCOPE)
RENDER_DIR = RUN.dir("renders")
CAPTURE_REPORT = RENDER_DIR / "capture_report.json"
RENDERS_MEASURED = False
CAPTURE: dict[str, object] = {}
CAPTURE_STATUS = "BLOCKED"
if not RENDER_CAN_RUN:
    report.blocked("CAPTURE", "allocation_insufficient", required_mib=RENDER_VALIDATE_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=RENDER_BLOCKER)
else:
    result = renderstage.capture(
        name="validation_set",
        stage_path=SCENE_VALIDATION,
        views=VIEWS,
        out_dir=RENDER_DIR,
        log_path=RUN.dir("logs") / "capture.log",
        width=RENDER_VALIDATE_WIDTH,
        height=RENDER_VALIDATE_HEIGHT,
        total_spp=RENDER_VALIDATE_TOTAL_SPP,
        knobs=K.values(),
        exposure_mode="ladder",
        exposure_time_s=float(EXPOSURE_LADDER.split(",")[0]),
        calibration_view=RENDER_EXPOSURE_CALIBRATION_VIEW,
        exposure_scope=RENDER_EXPOSURE_SCOPE,
        require_semantic_classes=REQUIRE_SEMANTIC_CLASSES,
        max_unlabelled_fraction=MAX_UNLABELLED_FRACTION,
        timeout_s=RENDER_VALIDATE_TIMEOUT_S,
        cache=CACHE,
        extra_flags=["--variant-prim", "/World/Environment", "--variant-settle-updates", str(RENDER_VARIANT_SETTLE_UPDATES)],
        nsys=NSYS_STAGE == "validation_set",
    )
    CAPTURE_STATUS = result.status
    if result.ok:
        CAPTURE = result.report
        RUN.register(CAPTURE_REPORT, role="report")
        RENDERS_MEASURED = True
        if result.nsys_rep is not None:
            RUN.register(result.nsys_rep, role="profile")
            NSYS_CSVS = perf.export_nsys_stats(result.nsys_rep, RUN.dir("reports") / "nsys", reports=tuple(NSYS_STATS_REPORTS))
            for csv_path in NSYS_CSVS:
                RUN.register(csv_path, role="table")
            stage.step(phase="nsys_stats", rep=result.nsys_rep.name, rep_mib=result.nsys_rep.stat().st_size / 2**20, csv_files=len(NSYS_CSVS))
    else:
        report.blocked("CAPTURE", "container_step_failed", detail=result.reason, log=str(result.log_path))

SIDECARS_COMPLETE = bool(CAPTURE.get("views", 0) == len(VIEWS)) if RENDERS_MEASURED else False
stage.done(CAPTURE_STATUS if RENDERS_MEASURED else "BLOCKED", rendered=CAPTURE.get("views", 0), expected=len(VIEWS), sidecars_complete=SIDECARS_COMPLETE)

# %% [markdown]
# ### 6.3 The Frames, Masks & Exposure
#
# The evidence of a render stage is the frames. Show every view with its depth, semantic and instance masks, list the classes the renderer produced against the classes the hierarchy carries, and plot the subject luminance per view against the exposure band. Where the set did not render the stage says so and draws the camera geometry only.

# %%
# show the rendered frames and masks, score the rendered classes, and plot the exposure per view
stage = report.start("RENDER FIGURE", rendered=RENDERS_MEASURED, views=len(VIEWS))
positions = np.array([v["position"] for v in VIEWS])
if RENDERS_MEASURED:
    LOADED = [renders.load_view(RENDER_DIR, v["name"]) for v in VIEWS]
    RENDERED_CLASSES = sorted({cls for view in LOADED for cls in view["sidecar"]["semantic"]["classes_present"]})
    UNLABELLED = pd.DataFrame([{"view": v["name"], "sun_variant": (view["sidecar"].get("variant") or {}).get("selection", "none"), "classes_present": len(view["sidecar"]["semantic"]["classes_present"]), "unlabelled_fraction": view["sidecar"]["semantic"]["unlabelled_fraction"], "median": view["sidecar"]["rgb_stats"]["median"], "clipped_fraction": view["sidecar"]["rgb_stats"]["clipped_fraction"], "exposure_time_s": view["sidecar"]["exposure"]["exposure_time_s"]} for v, view in zip(VIEWS, LOADED, strict=True)])
    display(UNLABELLED)
    EXPOSURE_IN_BAND = int(((UNLABELLED["median"] >= EXPOSURE_BAND_LOW) & (UNLABELLED["median"] <= EXPOSURE_BAND_HIGH) & (UNLABELLED["clipped_fraction"] <= EXPOSURE_CLIPPED_MAX)).sum())
    MASKS_AT_BAR = bool((UNLABELLED["classes_present"] >= REQUIRE_SEMANTIC_CLASSES).all() and (UNLABELLED["unlabelled_fraction"] <= MAX_UNLABELLED_FRACTION).all())
    fig = montage.grid_figure(LOADED, kinds=("rgb", "depth", "semantic", "instance"), max_views=len(LOADED), title=f"Validation render set, {len(LOADED)} views at {RENDER_VALIDATE_WIDTH}x{RENDER_VALIDATE_HEIGHT}, {RENDER_VALIDATE_TOTAL_SPP} spp")
    figures.publish(fig, RUN.dir("figures") / "render_montage.png", subject="every rendered view with its depth, semantic mask with the renderer's class legend, and instance mask", sidecar={"run_id": RUN.run_id, "views": [v["name"] for v in VIEWS], "rendered_classes": RENDERED_CLASSES, "per_view": UNLABELLED.to_dict(orient="records")}, dpi=FIGURE_DPI)
    fig = montage.exposure_histogram_figure({view["sidecar"]["view"]: renders.subject_luminance(view, EXPOSURE_DEPTH_BACKGROUND_FACTOR) for view in LOADED}, band=(EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH), medians={row["view"]: row["median"] for _, row in UNLABELLED.iterrows()})
    figures.publish(fig, RUN.dir("figures") / "render_exposure.png", subject="subject-pixel luminance distribution per rendered view against the exposure band, each view under its own validation sun and calibrated exposure", sidecar={"run_id": RUN.run_id, "band": [EXPOSURE_BAND_LOW, EXPOSURE_BAND_HIGH], "per_view": UNLABELLED.to_dict(orient="records"), "in_band": EXPOSURE_IN_BAND, "sun_directions": VALIDATION_SUN_DIRECTIONS}, dpi=FIGURE_DPI)
    stage.done("MEASURED", views=len(LOADED), rendered_classes=len(RENDERED_CLASSES), hierarchy_classes=len(PER_CLASS), masks_at_bar=MASKS_AT_BAR, exposure_in_band=f"{EXPOSURE_IN_BAND}/{len(UNLABELLED)}")
else:
    RENDERED_CLASSES = []
    MASKS_AT_BAR = False
    EXPOSURE_IN_BAND = 0
    fig = plt.figure(figsize=(13, 4.8))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=60, color=figures.ACCENT)
    ax3d.scatter([ENVELOPE["centre"][0]], [ENVELOPE["centre"][1]], [ENVELOPE["centre"][2]], s=140, color="#e5c07b", label="target centre")
    ax3d.set_xlabel("x (m)")
    ax3d.set_ylabel("y (m)")
    ax3d.set_zlabel("z (m)")
    ax3d.set_title(f"{len(VIEWS)} camera presets around the target, nothing rendered")
    ax = fig.add_subplot(1, 2, 2)
    ax.text(0.5, 0.5, f"nothing to show:\n{RENDER_BLOCKER or 'the capture step did not produce a report'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    figures.publish(fig, RUN.dir("figures") / "render_montage.png", subject="camera preset positions for the validation render set, shown because the set did not render", sidecar={"run_id": RUN.run_id, "views": VIEWS, "rendered": False, "blocker": RENDER_BLOCKER}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="nothing to show: the render set did not run, so there are no frames, masks or exposures to plot")

# %% [markdown]
# ## 7. LOD Curve
#
# ### 7.1 Assembling Both Axes
#
# The compute axis is on disk from week 3 and the fidelity axis comes from week 3's sweep against its measured noise floor. Assemble the curve from both, stating plainly if the sweep did not run, because a curve presented as complete when half of it is absent would be the misleading result this gate exists to prevent.

# %%
# assemble the LOD curve from the week 3 candidates and sweep
TEL.set_phase("lod_curve")
stage = report.start("LOD CURVE", threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO)
LOD = json.loads(run.Run.latest(RUNS_ROOT, "week_03", "reports/lod_candidates.json", modes=UPSTREAM_MODES).read_text(encoding="utf-8"))
GATE = json.loads(run.Run.latest(RUNS_ROOT, "week_03", "reports/sweep_gate.json", modes=UPSTREAM_MODES).read_text(encoding="utf-8"))
FIDELITY_AVAILABLE = bool(GATE.get("noise_floor_measured")) and Path(str(GATE.get("sweep_curve", ""))).is_file()
if FIDELITY_AVAILABLE:
    SWEEP_CURVE = pd.read_csv(GATE["sweep_curve"])
    CURVE = SWEEP_CURVE.copy()
else:
    CURVE = pd.DataFrame(LOD["candidates"])[["level", "target_ratio", "faces_after", "points_after", "bytes", "face_ratio", "point_ratio"]].copy()
CURVE["fidelity_measured"] = FIDELITY_AVAILABLE
CURVE["sweep_admissible"] = bool(GATE.get("sweep_admissible"))
CURVE["resolution_rung_spp"] = GATE.get("resolution_rung_spp")
display(CURVE)
CURVE_PATH = RUN.write_text(RUN.dir("reports") / "lod_curve.csv", CURVE.to_csv(index=False), role="table")
stage.done("MEASURED", candidates=int(CURVE["level"].nunique()), fidelity_axis_available=FIDELITY_AVAILABLE, sweep_admissible=bool(GATE.get("sweep_admissible")), blocker=str(GATE.get("blocker", "")), curve=CURVE_PATH.name)

# %% [markdown]
# #### The Curve

# %%
# plot both axes of the curve, or the compute axis with the missing axis named
stage = report.start("LOD CURVE FIGURE", candidates=int(CURVE["level"].nunique()), fidelity=FIDELITY_AVAILABLE)
if FIDELITY_AVAILABLE:
    fig = montage.lod_curve_figure(CURVE, threshold=LOD_FIDELITY_THRESHOLD, detect_ratio=LOD_DETECT_RATIO)
else:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(CURVE["faces_after"], CURVE["bytes"] / 2**20, marker="o")
    axes[0].set_xlabel("faces")
    axes[0].set_ylabel("overlay size (MiB)")
    axes[0].set_title("Compute axis, measured")
    axes[1].text(0.5, 0.5, f"nothing to show:\n{GATE.get('blocker', 'the sweep did not run')}", ha="center", va="center", transform=axes[1].transAxes, fontsize=10, color="#e5c07b")
    axes[1].set_title("Fidelity axis, not measured")
figures.publish(
    fig,
    RUN.dir("figures") / "lod_curve.png",
    subject="the fidelity-versus-compute curve with the measured noise floor and detect ratio, or the compute axis alone with the absent axis named",
    sidecar={"run_id": RUN.run_id, "curve": CURVE.to_dict(orient="records"), "fidelity_available": FIDELITY_AVAILABLE, "gate": GATE},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", candidates=int(CURVE["level"].nunique()), fidelity_available=FIDELITY_AVAILABLE)

# %% [markdown]
# ## 8. GPU Geometry Metrics
#
# ### 8.1 Budget & The Comparison Set
#
# NVIDIA Warp mesh queries measure what the image-space curve cannot: sampled point-to-surface distance in both directions, the chamfer distance as the sum of the directional means, and the F-score at physical tolerances. The comparison set covers the reconstruction end to end: the rebuilt candidate against the reference export with the contract's declared exclusions removed, the week 1 raw GLB import against the same reference, and every week 3 LOD rung against the scene it decimated. The queries run on the allocation device, and a missing CUDA device fails the stage rather than degrading to a CPU result presented as GPU evidence.

# %%
# assemble the comparison plan and assert the budget before building any BVH
TEL.set_phase("geometry_metrics")
stage = report.start("GEOMETRY METRICS PLAN", samples=GEOMETRY_METRICS_SAMPLES, tolerances_m=",".join(f"{t:g}" for t in GEOMETRY_TOLERANCES_M), required_mib=GEOMETRY_METRICS_REQUIRED_MIB)
RAW_ALIGNED_LAYER = RAW_INTERFACE_DIR / "raw_aligned.usda"
GEOMETRY_MAX_DISTANCE_M = ENVELOPE_RADIUS_M * GEOMETRY_MAX_DISTANCE_FACTOR
REFERENCE_EXCLUDES = tuple(EXCLUDE_SOURCE_PATHS)
COMPARISON_PLAN = [
    {"comparison": "rebuilt_vs_reference", "candidate": SCENE_V11, "reference": MODEL_A_STAGE, "present": SCENE_V11.exists()},
    {"comparison": "raw_vs_reference", "candidate": RAW_ALIGNED_LAYER, "reference": MODEL_A_STAGE, "present": RAW_ALIGNED_LAYER.exists()},
]
for lod_candidate in LOD["candidates"]:
    lod_scene, lod_source = Path(lod_candidate["scene"]), Path(lod_candidate["source_scene"])
    COMPARISON_PLAN.append({"comparison": f"{lod_candidate['level']}_vs_source", "candidate": lod_scene, "reference": lod_source, "present": lod_scene.exists() and lod_source.exists()})
for row in COMPARISON_PLAN:
    stage.step(comparison=row["comparison"], present=row["present"])
display(pd.DataFrame([{**row, "candidate": Path(row["candidate"]).name, "reference": Path(row["reference"]).name} for row in COMPARISON_PLAN]))
METRICS_BLOCKER = ""
try:
    allocation.require(GRANTED, GEOMETRY_METRICS_REQUIRED_MIB, what=f"the {len(COMPARISON_PLAN)}-comparison warp metrics set at {GEOMETRY_METRICS_SAMPLES:,} samples per direction")
except allocation.AllocationError as exc:
    METRICS_BLOCKER = str(exc)
METRICS_CAN_RUN = not METRICS_BLOCKER
stage.done("MEASURED" if METRICS_CAN_RUN else "BLOCKED", comparisons=len(COMPARISON_PLAN), inputs_missing=sum(1 for row in COMPARISON_PLAN if not row["present"]), max_distance_m=round(GEOMETRY_MAX_DISTANCE_M, 2), blocker=METRICS_BLOCKER or "none")

# %% [markdown]
# ### 8.2 Measuring
#
# Gather each stage's renderable meshes into a world-space triangle soup, sample every surface area-weighted under the project seed, and query the opposite surface's BVH for the nearest point on the device. Both directions matter: candidate-to-reference measures error the candidate adds, reference-to-candidate measures geometry the candidate is missing, and neither alone would catch a rebuild that dropped a component.

# %%
# run every present comparison on the allocation device and table the results
stage = report.start("GEOMETRY METRICS", comparisons=len(COMPARISON_PLAN), samples=GEOMETRY_METRICS_SAMPLES, seed=run.PROJECT_SEED)
GEOMETRY_RESULTS: list[dict[str, object]] = []
METRICS_TABLE = pd.DataFrame()
METRICS_MEASURED = False
METRICS_JSON = RUN.dir("reports") / "geometry_metrics.json"
REBUILT_CHAMFER_M = float("nan")
REBUILT_AT_BAR = False
if not METRICS_CAN_RUN:
    report.blocked("GEOMETRY METRICS", "allocation_insufficient", required_mib=GEOMETRY_METRICS_REQUIRED_MIB, granted_mib=GRANTED.budget_mib, detail=METRICS_BLOCKER)
    stage.done("BLOCKED", blocker=METRICS_BLOCKER)
else:
    DEVICE = geometry_metrics.require_cuda()
    SURFACES: dict[tuple[str, tuple[str, ...]], geometry_metrics.Surface] = {}
    for row in COMPARISON_PLAN:
        if not row["present"]:
            report.blocked("GEOMETRY METRICS", "comparison_input_absent", comparison=row["comparison"], candidate=str(row["candidate"]), reference=str(row["reference"]))
            continue
        reference_prefixes = REFERENCE_EXCLUDES if row["reference"] == MODEL_A_STAGE else ()
        for surface_path, surface_prefixes in ((row["candidate"], ()), (row["reference"], reference_prefixes)):
            surface_key = (str(surface_path), surface_prefixes)
            if surface_key not in SURFACES:
                SURFACES[surface_key] = geometry_metrics.gather_surface(surface_path, exclude_prefixes=surface_prefixes)
        result = geometry_metrics.compare(SURFACES[(str(row["candidate"]), ())], SURFACES[(str(row["reference"]), reference_prefixes)], samples=GEOMETRY_METRICS_SAMPLES, tolerances_m=GEOMETRY_TOLERANCES_M, seed=run.PROJECT_SEED, device=DEVICE, max_distance=GEOMETRY_MAX_DISTANCE_M)
        GEOMETRY_RESULTS.append({"comparison": row["comparison"], **result})
        stage.step(comparison=row["comparison"], chamfer_m=round(result["chamfer_m"], 6), fscore_finest=round(result["fscores"][0]["fscore"], 4))
    METRICS_MEASURED = len(GEOMETRY_RESULTS) > 0
    if not METRICS_MEASURED:
        stage.done("BLOCKED", reason="no comparison had both inputs on disk; weeks 1 and 3 publish them")
    else:
        METRICS_TABLE = pd.DataFrame([{"comparison": r["comparison"], "candidate_tris": r["candidate_triangles"], "reference_tris": r["reference_triangles"], "chamfer_m": r["chamfer_m"], "hausdorff_sampled_m": r["hausdorff_sampled_m"], "to_ref_mean_m": r["to_reference"]["mean_m"], "to_ref_p95_m": r["to_reference"]["p95_m"], "to_cand_mean_m": r["to_candidate"]["mean_m"], "to_cand_p95_m": r["to_candidate"]["p95_m"], **{f"fscore_{score['tolerance_m']:g}m": score["fscore"] for score in r["fscores"]}, "elapsed_s": r["elapsed_s"]} for r in GEOMETRY_RESULTS])
        display(METRICS_TABLE)
        METRICS_CSV = RUN.write_text(RUN.dir("reports") / "geometry_metrics.csv", METRICS_TABLE.to_csv(index=False), role="table")
        METRICS_JSON = RUN.write_json(METRICS_JSON, {"samples": GEOMETRY_METRICS_SAMPLES, "tolerances_m": GEOMETRY_TOLERANCES_M, "seed": run.PROJECT_SEED, "max_distance_m": GEOMETRY_MAX_DISTANCE_M, "device": DEVICE.alias, "chamfer_ceiling_m": GEOMETRY_CHAMFER_CEILING_M, "results": GEOMETRY_RESULTS}, role="report")
        rebuilt_rows = METRICS_TABLE.loc[METRICS_TABLE["comparison"] == "rebuilt_vs_reference", "chamfer_m"]
        REBUILT_CHAMFER_M = float(rebuilt_rows.iloc[0]) if len(rebuilt_rows) else float("nan")
        REBUILT_AT_BAR = bool(len(rebuilt_rows)) and REBUILT_CHAMFER_M <= GEOMETRY_CHAMFER_CEILING_M
        stage.done("MEASURED", comparisons=len(GEOMETRY_RESULTS), rebuilt_chamfer_m=round(REBUILT_CHAMFER_M, 6), ceiling_m=GEOMETRY_CHAMFER_CEILING_M, rebuilt_at_bar=REBUILT_AT_BAR, device=DEVICE.alias)

# %% [markdown]
# ### 8.3 The Metrics
#
# Chart the chamfer distance per comparison against the acceptance ceiling and the F-score against tolerance per comparison, so the geometric cost of every LOD rung sits on the same axes as the reconstruction error itself. Where the metrics did not run the stage says so and names the blocker.

# %%
# plot chamfer per comparison and the F-score against tolerance
stage = report.start("GEOMETRY METRICS FIGURE", measured=METRICS_MEASURED, comparisons=len(GEOMETRY_RESULTS))
if METRICS_MEASURED:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.2, 0.55 * len(METRICS_TABLE))))
    axes[0].barh(METRICS_TABLE["comparison"], METRICS_TABLE["chamfer_m"], color=figures.ACCENT)
    axes[0].axvline(GEOMETRY_CHAMFER_CEILING_M, color="#ff6b6b", linestyle="--", label=f"rebuilt ceiling {GEOMETRY_CHAMFER_CEILING_M:g} m")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("chamfer distance (m, log)")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"Chamfer per comparison, {GEOMETRY_METRICS_SAMPLES:,} samples per direction")
    for entry in GEOMETRY_RESULTS:
        axes[1].plot([score["tolerance_m"] for score in entry["fscores"]], [score["fscore"] for score in entry["fscores"]], marker="o", label=entry["comparison"])
    axes[1].set_xscale("log")
    axes[1].set_xlabel("tolerance (m, log)")
    axes[1].set_ylabel("F-score")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)
    axes[1].set_title("F-score against physical tolerance")
    figures.publish(fig, RUN.dir("figures") / "geometry_metrics.png", subject="warp-measured chamfer distance per comparison against the ceiling, and F-score against tolerance for raw, rebuilt and every LOD rung", sidecar={"run_id": RUN.run_id, "device": GEOMETRY_RESULTS[0]["device"], "samples": GEOMETRY_METRICS_SAMPLES, "chamfer_ceiling_m": GEOMETRY_CHAMFER_CEILING_M, "table": METRICS_TABLE.to_dict(orient="records")}, dpi=FIGURE_DPI)
    stage.done("MEASURED", comparisons=len(GEOMETRY_RESULTS), rebuilt_chamfer_m=round(REBUILT_CHAMFER_M, 6))
else:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.text(0.5, 0.5, f"nothing to show:\n{METRICS_BLOCKER or 'no comparison had both inputs on disk'}", ha="center", va="center", transform=ax.transAxes, color="#e5c07b")
    ax.set_title("Geometry metrics did not run")
    figures.publish(fig, RUN.dir("figures") / "geometry_metrics.png", subject="the geometry metrics stage did not run, shown with its blocker", sidecar={"run_id": RUN.run_id, "measured": False, "blocker": METRICS_BLOCKER or "inputs absent"}, dpi=FIGURE_DPI)
    stage.done("SKIPPED", reason="nothing to show: the metrics did not run, so there is no distance or F-score to plot")

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Week 4 Acceptance Criteria

# %%
# score every week 4 criterion against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", week=WEEK, criteria=6)
ACCEPT.record("W4-01", "Five sunshield layers exist as separate labelled meshes, every component subtree meets its floor, and the residual stays below its ceiling", passed=SUNSHIELD_AT_BAR and SUBTREES_AT_BAR and RESIDUAL_AT_BAR, measured=f"sunshield={SUNSHIELD_SELECTED}/{SUNSHIELD_LAYERS} components_at_bar={int(SUBTREE_TABLE['at_bar'].sum())}/{len(SUBTREE_TABLE)} meshes_claimed={SUBTREES['claimed']} residual_fraction={RESIDUAL_FRACTION:.4f} ceiling={RESIDUAL_FRACTION_CEILING}", evidence=str(SUBTREE_REPORT))
ACCEPT.record("W4-02", "Labels v1 is frozen with stable ids and every class present in the hierarchy corresponds to a subtree", passed=PRESENT_CLASSES > 0 and LABELS_PATH.exists() and len(CLASS_IDS) == len(LABELS), measured=f"classes={len(LABELS)} present_in_hierarchy={PRESENT_CLASSES} ids={len(CLASS_IDS)} zone_classes={len(zone_classes)}", evidence=str(LABELS_PATH))
ACCEPT.record("W4-03", "The label-coverage check runs against the composed hierarchy, the component gaps close without regression, and the labels reach the renderer", passed=(LABEL_PASSES and NO_REGRESSION and COMPOSE_AT_BAR and MASKS_AT_BAR) if RENDERS_MEASURED else None, measured=(f"label_coverage_passes={LABEL_PASSES} components_passing={COMPONENTS_PASSING}/{len(COMPONENT_FIELDS)} closed={len(CLOSED)} regressed={len(REGRESSED)} composed_bound={COMPOSE['verification']['bound_fraction']:.3f} rendered_classes={len(RENDERED_CLASSES)} masks_at_bar={MASKS_AT_BAR}" if RENDERS_MEASURED else f"unmeasured on the renderer: {RENDER_BLOCKER or 'capture failed'}; label_coverage_passes={LABEL_PASSES} composed_bound={COMPOSE['verification']['bound_fraction']:.3f}"), evidence=str(COVERAGE_REPORT))
ACCEPT.record("W4-04", "The MLI foil and truss composite are authored from measured tables with their band coverage recorded", passed=len(MATERIALS) == 2 and MLI_LAYER.exists(), measured=f"materials={len(MATERIALS)} library_total={MATERIAL_LIBRARY_SIZE} extrapolated={int(MATERIALS['band_extrapolated'].sum())}", evidence=str(MLI_LAYER))
ACCEPT.record("W4-05", "Render-validate produces the full preset set headless, each view under its own validation sun and calibrated exposure, with a complete sidecar and a labelled mask per render", passed=(SIDECARS_COMPLETE and MASKS_AT_BAR and len(VIEWS) == EXPOSURE_IN_BAND) if RENDERS_MEASURED else None, measured=(f"rendered={CAPTURE.get('views', 0)}/{len(VIEWS)} status={CAPTURE_STATUS} sidecars_complete={SIDECARS_COMPLETE} exposure_in_band={EXPOSURE_IN_BAND}/{len(VIEWS)} classes={len(RENDERED_CLASSES)}" if RENDERS_MEASURED else f"unmeasured: {RENDER_BLOCKER or 'container step failed'}"), evidence=str(CAPTURE_REPORT) if RENDERS_MEASURED else "none")
ACCEPT.record("W4-06", "Warp geometry metrics run on the allocation device across raw, rebuilt and every LOD rung, and the rebuilt-versus-reference chamfer stays below its ceiling", passed=(METRICS_MEASURED and all(row["present"] for row in COMPARISON_PLAN) and REBUILT_AT_BAR) if METRICS_CAN_RUN else None, measured=(f"comparisons={len(GEOMETRY_RESULTS)}/{len(COMPARISON_PLAN)} rebuilt_chamfer_m={REBUILT_CHAMFER_M:.6f} ceiling_m={GEOMETRY_CHAMFER_CEILING_M} samples={GEOMETRY_METRICS_SAMPLES} device={GEOMETRY_RESULTS[0]['device']}" if METRICS_MEASURED else f"unmeasured: {METRICS_BLOCKER or 'no comparison had both inputs on disk'}"), evidence=str(METRICS_JSON) if METRICS_MEASURED else "none")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.2 Acceptance Figure

# %%
# chart the acceptance verdict per criterion
stage = report.start("ACCEPTANCE FIGURE", criteria=len(ACCEPT.criteria))
table = ACCEPT.frame()
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(11, max(2.8, 0.62 * len(table))))
ax.barh(table["id"], [1] * len(table), color=[palette[v] for v in table["verdict"]])
for position, (_, row) in enumerate(table.iterrows()):
    ax.text(0.02, position, f"{row['verdict']}  {row['measured'][:76]}", va="center", fontsize=8, color="#121212" if row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{WEEK} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every week 4 acceptance criterion", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts, "criteria": ACCEPT.payload()["criteria"]}, dpi=FIGURE_DPI)
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.3 Publish, Manifest & Compute

# %%
# install this week's artifacts, write the manifest and close the compute record
stage = report.start("PUBLISH", destination=INTERFACE_DIR)
published_rows = []
for source in (LABELS_PATH, SUBTREE_OVERLAY, MLI_LAYER, COMPOSE_LAYER, SCENE_V11):
    destination = INTERFACE_DIR / source.name
    shutil.copy2(source, destination)
    identical = run.sha256_file(source) == run.sha256_file(destination)
    published_rows.append({"artifact": source.name, "bytes": destination.stat().st_size, "identical": identical})
    stage.step(artifact=source.name, identical=identical)
    if not identical:
        raise OSError(f"deployed copy differs from the run copy: {destination}")
display(pd.DataFrame(published_rows))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", published=len(published_rows), artifacts=len(MANIFEST_ROWS), manifest=MANIFEST_OUT.name)

# %% [markdown]
# #### Compute Across The Week

# %%
# stop sampling and plot what the week consumed
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="nothing to show: the notebook completed inside one sampling interval", interval_s=TELEMETRY_INTERVAL_S)
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {WEEK}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU utilisation and memory, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "peak_cpu_pct": float(COMPUTE["cpu_pct"].max()), "peak_ram_gib": float(COMPUTE["ram_used_gib"].max()), "peak_gpu_mem_mib": float(COMPUTE["gpu_mem_mib"].max()), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()), peak_ram_gib=float(COMPUTE["ram_used_gib"].max()))

# %% [markdown]
# #### Per-Stage Timing, VRAM & NVTX Ranges
#
# The plot shows the shape of the week; the tables carry the numbers a claim can cite. The phase table aggregates the telemetry samples by section into duration, CPU, GPU utilisation and peak VRAM. The NVTX table combines the named range statistics every container render step measured on its own clock, so stage load, render, readback and encode carry counts and spread whether or not a profiler was attached.

# %%
# aggregate telemetry by phase and collect the NVTX range statistics from every container report under this run
stage = report.start("PERF TABLES", run_root=RUN.root)
PHASE_ROWS, NVTX_ROWS = 0, 0
if not COMPUTE.empty:
    PHASE_TABLE = perf.phase_table(COMPUTE)
    PHASE_ROWS = len(PHASE_TABLE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    display(PHASE_TABLE)
NVTX_REPORTS = perf.find_nvtx_reports(RUN.root)
if NVTX_REPORTS:
    NVTX_TABLE = perf.nvtx_table(NVTX_REPORTS, run_root=RUN.root)
    NVTX_ROWS = len(NVTX_TABLE)
    RUN.write_text(RUN.dir("reports") / "nvtx_ranges.csv", NVTX_TABLE.to_csv(index=False), role="table")
    display(perf.nvtx_rollup(NVTX_TABLE))
stage.done("MEASURED" if PHASE_ROWS or NVTX_ROWS else "SKIPPED", phases=PHASE_ROWS, nvtx_rows=NVTX_ROWS, nvtx_reports=len(NVTX_REPORTS), reason="none" if PHASE_ROWS or NVTX_ROWS else "no telemetry samples and no container render report exist under this run")

# %% [markdown]
# ### 9.4 Run Summary & Feeds Into Week 5

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(), "run_mode": K.run_mode, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts,
    "sunshield_layers": SUNSHIELD_SELECTED, "components_at_bar": int(SUBTREE_TABLE["at_bar"].sum()), "meshes_claimed": SUBTREES["claimed"],
    "label_classes": len(LABELS), "label_coverage_passes": LABEL_PASSES, "active_meshes": ACTIVE_MESHES, "compose_bound_fraction": COMPOSE["verification"]["bound_fraction"],
    "contract_checks": VERDICT["checks"], "gaps_closed_this_week": CLOSED, "gaps_open": STILL_OPEN, "regressed": REGRESSED,
    "materials_added": len(MATERIALS), "renders_measured": RENDERS_MEASURED, "render_status": CAPTURE_STATUS, "rendered_classes": RENDERED_CLASSES, "exposure_in_band": EXPOSURE_IN_BAND, "render_blocker": RENDER_BLOCKER or "none",
    "lod_candidates": int(CURVE["level"].nunique()), "lod_fidelity_axis_available": FIDELITY_AVAILABLE,
    "geometry_metrics_measured": METRICS_MEASURED, "geometry_comparisons": len(GEOMETRY_RESULTS), "rebuilt_chamfer_m": REBUILT_CHAMFER_M if METRICS_MEASURED else None, "geometry_metrics_blocker": METRICS_BLOCKER or "none",
    "mlflow": TRACKER.state(), "artifacts": len(RUN.artifacts), "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "plan_revision": PLAN["revision"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{WEEK} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 9.5 What Week 5 Picks Up
#
# The hierarchy is assembled, composed and labelled in the form the renderer reads, so week 5 closes G1-02 and G1-04 at their bars: the rebuild verified against the acceptance checks on a candidate composed entirely from published layers, and the lighting closed on histogram evidence from renders taken under an exposure calibrated per preset. The scale validation moves from the whole-observatory bound this phase has been using to per-component extents, which is the only basis on which a 6.5 m primary claim can be made.
#
# The working-LOD decision, DP-G1-A, reads the curve assembled here, both axes of it, and decides against the measured noise floor rather than assuming a curve exists.
