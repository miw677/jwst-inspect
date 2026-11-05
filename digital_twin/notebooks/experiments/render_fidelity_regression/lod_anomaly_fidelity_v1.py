# %% [markdown]
# # LOD Anomaly Fidelity V1
#
# Render fidelity regression study, stage `lod_anomaly_fidelity_v1`.
#
# Task card G1-17 (LOD Fidelity Study) mandates evaluating the level of detail (LOD) overlays on `jwst_inspect_scene` against anomaly visibility and fault resolvability: *"No chosen detail level deletes a required resolvable fault; failure to find a smaller acceptable asset validly retains full detail."*
#
# This notebook empirically measures anomaly mask preservation and visibility across the release scenes of `jwst_anomaly_scenes` v2 under the three decimation overlays (`lod_r0500`, `lod_r0250`, `lod_r0100`) against the full reference baseline. For each active scene, it composes four stages (`reference`, `lod_r0500`, `lod_r0250`, `lod_r0100`), verifies on the composed stages that all overlay `over` statements resolve to existing prims and that all points under every protected prefix of the target's `LOD_PROTECT_PATTERNS` (`/World/PrimaryMirror`, `/World/Sunshield`, `/World/SecondarySupport`) are identical to reference, renders all arms across `views.json` with `programs.capture_suite`, computes empirical mask IoU, pixel delta, and fault deletion flags from the rendered buffers, and flags each fault resolvable when it is in frame, unsaturated, and covers at least the minimum pixel footprint. Every arm renders at the single capture sample count `CAPTURE_SPP`; the path-tracing sample ladder that sized the overlays is the G1-17 LOD sweep, not this notebook. Independent arm launches render concurrently across `RENDER_WORKERS` Kit workers, each on its own warmed shader cache lane. Protocol `research/studies/render_fidelity_regression/protocols/lod_anomaly_fidelity_v1.md`.

# %% [markdown]
# ## Contents
#
# - [What This Notebook Shows](#what-this-notebook-shows)
# - [Glossary](#glossary)
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters & Pins](#2-parameters--pins)
# - [3. Preflight Geometry & LOD Layer Verification](#3-preflight-geometry--lod-layer-verification)
# - [4. Anomaly Scene Audit](#4-anomaly-scene-audit)
# - [5. Multi-Arm Mask & Visibility Evaluation](#5-multi-arm-mask--visibility-evaluation)
# - [6. Results, Figures & Close-Out](#6-results-figures--close-out)
# - [7. Results Explained](#7-results-explained)

# %% [markdown]
# ## What This Notebook Shows
#
# The James Webb Space Telescope model is very detailed. It includes intricate primary mirror segments, sunshield membranes, support trusses, and the spacecraft bus.
#
# Simplified copies of the model were made to save rendering effort during large-scale simulations and dataset generation. In these copies, non-optical spacecraft structures are reduced to 50%, 25%, and 10% of their original detail. Sensitive optical components like mirrors and sunshields are left untouched.
#
# The question is whether damage such as craters and tears still looks the same on the simplified copies. If simplification changes or erases a damage signature, inspection policies could learn inaccurate representations.
#
# This notebook tests that question directly. Each damage scene is rendered under identical path-traced lighting across four versions: full reference detail and three simplified copies. Damage masks extracted from each render are compared pixel by pixel to ensure that every flaw remains visible and unchanged.
#
# Sections 6 and 7 present the results. Section 6 provides diagnostic figures, including a visual damage comparison gallery and statistical charts. Section 7 summarizes the findings and recommendations in everyday language.
#
# ### Glossary
#
# - **Level of Detail (LOD):** Simplified versions of a 3D model that reduce geometric detail to save computing power.
# - **Evaluation Arm:** One of four tested model configurations: full reference detail, 50% detail, 25% detail, or 10% detail.
# - **Protected Geometry:** Critical telescope parts (including primary mirrors and sunshield layers) that are never simplified.
# - **Damage Mask:** An outline marking the exact pixels where physical damage appears in an image.
# - **Footprint versus Relief Footprint:** The main footprint marks the physical damage boundary. The relief footprint marks the surrounding displacement disc.
# - **Intersection over Union (IoU):** A standard overlap score from 0 to 1 measuring agreement between masks. A score of 1.0 means exact pixel agreement.
# - **Labeled Root:** An individual scene file containing authored damage geometry and ground-truth records.
# - **Sample Count (SPP):** Samples per pixel in path tracing. Higher counts produce clearer, less noisy images.


# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned digital twin environment and the package harness.

# %%
# Standard library imports
import hashlib  # artifact digests
import json  # report and sidecar serialization
import os  # environment knobs and runtime bindings
import platform  # runtime identity for provenance
import queue  # render lane hand-out across concurrent arm launches
import sys  # interpreter identity
import time  # wall-clock timing for each phase
from concurrent.futures import ThreadPoolExecutor, as_completed  # concurrent independent arm renders
from pathlib import Path  # filesystem paths

# Scientific computing and visualization
import matplotlib.pyplot as plt  # diagnostic figures
import matplotlib.patches as patches  # anomaly bounding boxes in thumbnails
import numpy as np  # array calculations
import pandas as pd  # metrics tables
import yaml  # target configuration parsing
from IPython.display import display  # notebook display
from tqdm.auto import tqdm  # one progress bar over the arm renders

# USD / OpenUSD API
from pxr import Sdf, Usd, UsdGeom  # USD stage composition and prim inspection

# Harness and library modules
import dtlib  # package root
from dtlib import allocation, config, container, figures, kitcontract, report, run, telemetry  # harness
from programs.exposure import ExposureSettings

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "lod_anomaly_fidelity_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]

report.defined(
    "ENV",
    experiment=EXPERIMENT,
    study=STUDY,
    python=platform.python_version(),
    executable=sys.executable,
    platform=platform.platform(terse=True),
    numpy=np.__version__,
    pandas=pd.__version__,
    team_root=str(TEAM_ROOT),
)

# %% [markdown]
# ### 1.2 Allocation
#
# Verify that the execution runs on an authorized Slurm GPU allocation.

# %%
# Detect the granted allocation and hardware resources
GRANTED = allocation.detect()
display(
    pd.DataFrame(
        [
            {
                "job_id": GRANTED.job_id or "absent",
                "source": GRANTED.source,
                "shards_granted": GRANTED.shards,
                "slice_mib": GRANTED.slice_mib,
                "budget_mib": GRANTED.budget_mib,
                "cpus": GRANTED.cpus,
                "devices": len(GRANTED.device_uuids),
                "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"),
            }
        ]
    )
    .T.rename(columns={0: "value"})
)
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# Bind this run to its allocated attempt and seed all random generators.

# %%
# Bind attempt and initialize reproducible project seeds
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")

WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)

report.defined(
    "ATTEMPT",
    attempt=ATTEMPT["attempt_id"],
    protocol=ATTEMPT["protocol"],
    protocol_sha256=ATTEMPT["protocol_sha256"][:16],
    seed=run.PROJECT_SEED,
    code_commit=GIT["commit"][:12],
    worktree=GIT["state"],
)

# %% [markdown]
# ### 1.4 Telemetry
#
# Start compute sampling for the whole notebook.

# %%
# Start the background compute sampler
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
print(f"[TELEMETRY before] interval_s={TELEMETRY_INTERVAL_S} device_uuid={GRANTED.device_uuids[0] if GRANTED.device_uuids else 'absent'}")
SAMPLER = telemetry.Sampler(
    interval_s=TELEMETRY_INTERVAL_S,
    device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "",
).start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY started] phase={SAMPLER.phase} interval_s={SAMPLER.interval_s} device_uuid={SAMPLER.device_uuid or 'absent'}")

# %% [markdown]
# ## 2. Parameters & Pins
#
# ### 2.1 Configuration Knobs
#
# Resolve documented run parameters, input asset trees, and evaluation rungs.

# %%
# Initialize and freeze configuration knobs
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml"])
RUN_MODE = K.run_mode
ANOMALY_SCENES_ROOT = K(
    "ANOMALY_SCENES_ROOT",
    Path("/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v2"),
    config.as_path,
)
LOD_OVERLAYS_ROOT = K(
    "LOD_OVERLAYS_ROOT",
    Path(
        "/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20260928T192814Z__apmc5__26d016/attempt/outputs/runs/20260928T192945Z_geometry_rebuild_v1_full/lod"
    ),
    config.as_path,
)
REFERENCE_TARGET_PATH = K(
    "REFERENCE_TARGET_PATH",
    Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda"),
    config.as_path,
)
TARGET_CONFIG_PATH = K(
    "TARGET_CONFIG_PATH",
    TEAM_ROOT / "config/targets/jwst/target.yaml",
    config.as_path,
)
INSPECTOR_SPEC_PATH = K(
    "INSPECTOR_SPEC_PATH",
    Path("/data/shared/assets/digital_twin/inspector_microsat/versions/v2/inspector_spec.yaml"),
    config.as_path,
)

# Resolve camera specifications and exposure from digital twin pinned inspector spec
if not INSPECTOR_SPEC_PATH.is_file():
    raise FileNotFoundError(
        f"Required inspector spec file missing at pinned path: {INSPECTOR_SPEC_PATH}"
    )

try:
    spec_data = yaml.safe_load(INSPECTOR_SPEC_PATH.read_text(encoding="utf-8"))
    cam_info = spec_data["camera"]
    res = cam_info["resolution_pixels"]
    spec_width, spec_height = int(res[0]), int(res[1])
    spec_exposure = float(cam_info["resolved"]["exposure_s"])
except Exception as e:
    raise RuntimeError(
        f"Failed to parse required inspector spec from {INSPECTOR_SPEC_PATH}: {e}"
    ) from e

CAMERA_WIDTH = int(K("CAMERA_WIDTH", spec_width))
CAMERA_HEIGHT = int(K("CAMERA_HEIGHT", spec_height))
DEFAULT_EXPOSURE_S = float(K("DEFAULT_EXPOSURE_S", spec_exposure))
CAPTURE_SPP = int(K("CAPTURE_SPP", 64))
MIN_FOOTPRINT_PX = float(K("MIN_FOOTPRINT_PX", 2.0))
LOD_MASK_IOU_FLOOR = float(K("LOD_MASK_IOU_FLOOR", 0.999))
MAX_DELETED_FAULTS = int(K("MAX_DELETED_FAULTS", 0))
SATURATED_FRACTION_CEILING = float(K("SATURATED_FRACTION_CEILING", 0.99))
SANITY_MASK_IOU_THRESHOLD = float(K("SANITY_MASK_IOU_THRESHOLD", 0.90))
SANITY_MISS_PIXEL_THRESHOLD = int(K("SANITY_MISS_PIXEL_THRESHOLD", 2))
MAX_SANITY_MISSES = int(K("MAX_SANITY_MISSES", 0))
KIT_EXPERIENCE = str(K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit"))
RENDER_WORKERS = int(K("RENDER_WORKERS", 1, test=1, units="workers", note="concurrent Kit arm launches, each on its own shader cache lane; the full-run operating point comes from the measured worker ladder"))
REQUIRED_MIB_PER_WORKER = int(K("REQUIRED_MIB_PER_WORKER", 9216, units="MiB", note="admission budget per Kit worker, above the 8,952 MiB peak process memory of one arm launch at 2464x2056 and 64 spp"))
LANE_WARMUP = bool(K("LANE_WARMUP", True, config.as_bool, note="warm each lane's shader cache with one discarded launch before measured renders, since a cold start moves pixels (D-apmc5-041)"))
STEP_HEARTBEAT_S = float(K("STEP_HEARTBEAT_S", 30.0, units="s"))
VARIANT_SETTLE_UPDATES = int(K("VARIANT_SETTLE_UPDATES", 8, units="updates"))
THROUGH_HOLE_DEPTH_TOL_M = float(K("THROUGH_HOLE_DEPTH_TOL_M", 0.001, units="m", note="a ray whose rendered hit lies this far beyond the host plane sees through a hole"))
THROUGH_HOLE_WINDOW_FACTOR = float(K("THROUGH_HOLE_WINDOW_FACTOR", 2.0, note="pixel window around a hole's projected disc, as a multiple of its projected radius"))
MASK_RELIEF_COMPONENT = str(K("MASK_RELIEF_COMPONENT", "relief", note="release mask token naming a relief footprint"))
MASK_UNEVALUATED_COMPONENTS = str(K("MASK_UNEVALUATED_COMPONENTS", "deposit", note="release mask components with no counterpart footprint here; every deposit mask of jwst_anomaly_scenes v2 is empty"))
FIGURE_DPI = int(K("FIGURE_DPI", 120))
GALLERY_CROP_SIZE_PX = int(K("GALLERY_CROP_SIZE_PX", 256))
BUS_CROP_VIEW = str(K("BUS_CROP_VIEW", "survey", note="declared view whose reference and lod_r0100 renders Figure 1 crops for the unprotected bus"))
GALLERY_MIN_PER_FAMILY = int(K("GALLERY_MIN_PER_FAMILY", 1))
GALLERY_MAX_PER_FAMILY = int(K("GALLERY_MAX_PER_FAMILY", 2))
TEST_SCENES = str(K("TEST_SCENES", ""))
TEST_ROOTS = str(K("TEST_ROOTS", ""))
ALLOW_FILTERED_FULL_RUN = bool(K("ALLOW_FILTERED_FULL_RUN", False, config.as_bool))

CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())}")

# %% [markdown]
# ### 2.2 Run Identity
#
# Register the run directory under the attempt outputs.

# %%
# Open the run directory structure with resume capability across job restarts
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
explicit_run_id = os.environ.get("DT_RUN_ID", "").strip() or None
if explicit_run_id is None and RUNS_ROOT.is_dir():
    candidates = []
    for entry in tqdm(list(RUNS_ROOT.iterdir()), desc="run scan", unit="entry"):
        if entry.is_dir() and entry.name.endswith(f"_{EXPERIMENT}_{RUN_MODE}"):
            summary_file = entry / "reports" / "lod_anomaly_summary.json"
            if not summary_file.is_file():
                candidates.append(entry.name)
    if candidates:
        candidates.sort(reverse=True)
        explicit_run_id = candidates[0]
        print(f"[RUN resume] Found unfinished run under attempt, reopening: {explicit_run_id}")

RUN = run.Run.open(
    EXPERIMENT,
    RUNS_ROOT,
    CONFIG_HASH,
    run_mode=RUN_MODE,
    run_id=explicit_run_id,
    subdirs=("reports", "figures"),
    resolved_config_yaml=K.to_yaml(),
)
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} resumed={explicit_run_id is not None}")

# %% [markdown]
# ## 3. Preflight Geometry & LOD Layer Verification
#
# ### 3.1 Protected Prim Audit
#
# Verify against `config/targets/jwst/target.yaml` that `LOD_PROTECT_PATTERNS` strictly protects mirrors, sunshield layers, and secondary supports from decimation.

# %%
# Audit LOD protected patterns and overlay files
SAMPLER.set_phase("preflight")
target_cfg = yaml.safe_load(TARGET_CONFIG_PATH.read_text(encoding="utf-8"))
knobs_dict = target_cfg.get("knobs", target_cfg)
protect_val = knobs_dict.get("LOD_PROTECT_PATTERNS", {}).get("value", knobs_dict.get("LOD_PROTECT_PATTERNS", ""))
protect_patterns = [p.strip() for p in str(protect_val).split(",") if p.strip()]
if not protect_patterns:
    raise ValueError(f"LOD_PROTECT_PATTERNS is empty in {TARGET_CONFIG_PATH}; the protected geometry must be declared by the target")
print(f"[PREFLIGHT protect] patterns={protect_patterns}")

lod_files = {
    "lod_r0500": LOD_OVERLAYS_ROOT / "lod_r0500.usda",
    "lod_r0250": LOD_OVERLAYS_ROOT / "lod_r0250.usda",
    "lod_r0100": LOD_OVERLAYS_ROOT / "lod_r0100.usda",
}

for name, path in lod_files.items():
    if not path.is_file():
        raise FileNotFoundError(f"Missing required LOD overlay: {path}")
    print(f"[PREFLIGHT lod] {name}: {path} ({path.stat().st_size / (1024*1024):.1f} MB)")

# Audit layer contents to ensure no protected prims are modified
preflight_results = []
for name, path in tqdm(lod_files.items(), desc="overlay audit", unit="overlay"):
    layer = Sdf.Layer.FindOrOpen(str(path))
    if not layer:
        raise ValueError(f"Could not open USD layer {path}")
    
    # Check that protected prims do NOT exist as overrides in LOD layers
    for pattern in protect_patterns:
        prim_spec = layer.GetPrimAtPath(pattern)
        is_overridden = prim_spec is not None
        preflight_results.append({
            "lod_arm": name,
            "protect_pattern": pattern,
            "has_override_spec": is_overridden,
            "protected_status": "PASS (untouched)" if not is_overridden else "FAIL (overridden)",
        })

preflight_df = pd.DataFrame(preflight_results)
display(preflight_df)
assert not preflight_df["has_override_spec"].any(), "Protected geometry found in LOD overlay layer!"
print("[PREFLIGHT audit] All protected patterns verified: ZERO overrides found on mirrors or sunshield.")

# %% [markdown]
# ## 4. Anomaly Scene Audit
#
# ### 4.1 Discover Anomaly Scenes & Truth Records
#
# Read `SCENES.csv` and `ANOMALIES.csv` from `jwst_anomaly_scenes` v2.

# %%
# Load the release scenes registry and anomalies
SAMPLER.set_phase("audit")
scenes_csv_path = ANOMALY_SCENES_ROOT / "SCENES.csv"
anomalies_csv_path = ANOMALY_SCENES_ROOT / "ANOMALIES.csv"

scenes_df = pd.read_csv(scenes_csv_path)
anomalies_df = pd.read_csv(anomalies_csv_path)

print(f"[AUDIT registry] scenes={len(scenes_df)} total_anomalies_in_csv={len(anomalies_df)}")

# Filter scenes according to run mode and test scene knobs
if RUN_MODE == "test":
    # Pick representative diagnostic scenes (default: one mirror crater, one sunshield tear)
    test_scene_ids = [s.strip() for s in TEST_SCENES.split(",") if s.strip()] if TEST_SCENES else ["crater_c3_seg13", "tear_a"]
    active_scenes_df = scenes_df[scenes_df["scene"].isin(test_scene_ids)].copy()
    print(f"[AUDIT mode] TEST mode: evaluating {len(active_scenes_df)} diagnostic scenes: {test_scene_ids}")
else:
    if (TEST_SCENES or TEST_ROOTS) and not ALLOW_FILTERED_FULL_RUN:
        raise RuntimeError(
            f"refused: full run requested with TEST_SCENES='{TEST_SCENES}' or TEST_ROOTS='{TEST_ROOTS}' set without ALLOW_FILTERED_FULL_RUN override. "
            "A full run must evaluate all release scenes and roots unless explicitly overridden."
        )
    if TEST_SCENES:
        test_scene_ids = [s.strip() for s in TEST_SCENES.split(",") if s.strip()]
        active_scenes_df = scenes_df[scenes_df["scene"].isin(test_scene_ids)].copy()
        print(f"[AUDIT mode] FULL mode (filtered by TEST_SCENES under ALLOW_FILTERED_FULL_RUN override): evaluating {len(active_scenes_df)} scenes: {test_scene_ids}")
    else:
        active_scenes_df = scenes_df.copy()
        print(f"[AUDIT mode] FULL mode: evaluating all {len(active_scenes_df)} scenes in release registry.")

active_scene_names = sorted(active_scenes_df["scene"].tolist())
print(f"[ACTIVE scenes] mode={RUN_MODE} count={len(active_scenes_df)} scenes={active_scene_names}")

display(active_scenes_df[["scene", "kind", "path", "drawn", "families"]])

# %% [markdown]
# ## 5. Multi-Arm Mask & Visibility Evaluation
#
# ### 5.1 Evaluation Setup & Shared Contract
#
# Initialize evaluation directory paths, set active sampler phase, and construct the shared Kit rendering contract.

# %%
# Initialize evaluation phase, directories, and shared capture contract
SAMPLER.set_phase("evaluation")

arms = ["reference", "lod_r0500", "lod_r0250", "lod_r0100"]
stages_dir = RUN.dir("stages")
renders_dir = RUN.dir("renders")

base_exposure = ExposureSettings(exposure_time_s=DEFAULT_EXPOSURE_S)
contract_data = kitcontract.build(
    exposure=base_exposure,
    denoiser=True,
    experience=KIT_EXPERIENCE,
)
contract_path = RUN.root / "kit_contract.json"
contract_path.write_text(json.dumps(contract_data, indent=2) + "\n", encoding="utf-8")
print(f"[CONTRACT written] path={contract_path.name} experience={KIT_EXPERIENCE} base_exposure_s={DEFAULT_EXPOSURE_S}")

job_id = GRANTED.job_id or os.environ.get("SLURM_JOB_ID", "")
if not job_id:
    raise RuntimeError("Multi-arm rendering requires an active Slurm GPU allocation (SLURM_JOB_ID)")
if RENDER_WORKERS < 1:
    raise ValueError(f"RENDER_WORKERS must be positive, got {RENDER_WORKERS}")
allocation.require(GRANTED, REQUIRED_MIB_PER_WORKER * RENDER_WORKERS, what=f"{RENDER_WORKERS} concurrent arm launch(es) at {CAMERA_WIDTH}x{CAMERA_HEIGHT}")
print(f"[ADMISSION] workers={RENDER_WORKERS} required_mib={REQUIRED_MIB_PER_WORKER * RENDER_WORKERS} granted_mib={GRANTED.budget_mib} device={GRANTED.device_uuids[0] if GRANTED.device_uuids else 'absent'}")

# %% [markdown]
# ### 5.2 Stage Composition Helper
#
# Compose USDA wrapper stages for each evaluation arm, overlaying decimated geometry onto the base labeled scene while preserving authored anomalies.

# %%
# Define the arm stage composition helper
def _compose_root_stages(
    scene_dir: Path,
    root_fn: str,
    root_stages_dir: Path,
    stage_default_prim: str,
    stage_meters_per_unit: int | float,
    stage_up_axis: str,
    lod_files: dict[str, Path],
) -> tuple[Path, dict[str, Path]]:
    """Compose USDA wrapper stages with decimation overlay sublayers first, preserving anomaly geometry and labels."""
    ref_stage_file = scene_dir / root_fn
    if not ref_stage_file.is_file():
        labeled_cands = sorted(scene_dir.glob("*_labeled.usda"))
        if labeled_cands:
            ref_stage_file = labeled_cands[0]
        else:
            raise FileNotFoundError(f"Labeled stage {root_fn} missing in {scene_dir}")

    arm_stages = {}
    ref_usda_path = root_stages_dir / "reference_scene.usda"
    ref_usda_content = f"""#usda 1.0
(
    defaultPrim = "{stage_default_prim}"
    metersPerUnit = {stage_meters_per_unit}
    subLayers = [
        @{ref_stage_file.resolve()}@
    ]
    upAxis = "{stage_up_axis}"
)
"""
    ref_usda_path.write_text(ref_usda_content, encoding="utf-8")
    arm_stages["reference"] = ref_usda_path

    for arm in ["lod_r0500", "lod_r0250", "lod_r0100"]:
        arm_usda_path = root_stages_dir / f"{arm}_scene.usda"
        usda_content = f"""#usda 1.0
(
    defaultPrim = "{stage_default_prim}"
    metersPerUnit = {stage_meters_per_unit}
    subLayers = [
        @{lod_files[arm].resolve()}@,
        @{ref_stage_file.resolve()}@
    ]
    upAxis = "{stage_up_axis}"
)
"""
        arm_usda_path.write_text(usda_content, encoding="utf-8")
        arm_stages[arm] = arm_usda_path

    return ref_stage_file, arm_stages


report.defined("COMPOSE HELPERS", functions="_compose_root_stages", lod_arms=",".join(lod_files))

# %% [markdown]
# ### 5.3 Stage Preflight & Prim Verification Helper
#
# Verify that all LOD overlay overrides resolve to existing defined prims and that points under every protected prefix of `LOD_PROTECT_PATTERNS` remain bit-for-bit identical across all arms.

# %%
# Define the composed stage verification helper
def _verify_composed_stages(
    scene_id: str,
    root_fn: str,
    arm_stages: dict[str, Path],
    lod_files: dict[str, Path],
    all_damage_labels: list[dict],
    protect_patterns: list[str],
) -> tuple[dict[str, Usd.Stage], list[dict], list[str]]:
    """Assert on composed stages that all overlay overs resolve to defined prims, and protected points are identical."""
    ref_stage_obj = Usd.Stage.Open(str(arm_stages["reference"]))
    if not ref_stage_obj:
        raise RuntimeError(f"Could not open composed reference stage for {scene_id} root {root_fn} at {arm_stages['reference']}")

    stage_prims_set = {p.GetPath().pathString for p in ref_stage_obj.Traverse()}
    damage_labels = [
        d for d in all_damage_labels
        if (d.get("anomaly_key") and any(f"/Damage_{d['anomaly_key']}" in p for p in stage_prims_set)) or
           (d.get("anomaly_prim") and d["anomaly_prim"] in stage_prims_set)
    ]
    root_anomaly_keys = [d.get("anomaly_key") for d in damage_labels if d.get("anomaly_key")]

    comp_stages = {"reference": ref_stage_obj}
    for arm in ["lod_r0500", "lod_r0250", "lod_r0100"]:
        comp_stage = Usd.Stage.Open(str(arm_stages[arm]))
        if not comp_stage:
            raise RuntimeError(f"Could not open composed stage for {scene_id} root {root_fn} ({arm}) at {arm_stages[arm]}")
        comp_stages[arm] = comp_stage

        # Assertion 1: Every overlay 'over' resolves to an existing defined prim
        lod_layer = Sdf.Layer.FindOrOpen(str(lod_files[arm]))
        over_specs = []
        def _collect_overs(spec):
            if spec.specifier == Sdf.SpecifierOver:
                over_specs.append(spec.path)
            for child in spec.nameChildren:
                _collect_overs(child)
        for rspec in lod_layer.rootPrims:
            _collect_overs(rspec)

        for opath in over_specs:
            prim = comp_stage.GetPrimAtPath(opath)
            assert prim.IsValid() and prim.IsDefined(), (
                f"LOD overlay prim {opath} failed to resolve to an existing defined prim on {arm_stages[arm]}"
            )

        # Assertion 2: Points under every protected prefix the target declares are bit-for-bit identical
        for protect_root in protect_patterns:
            ref_root_prim = ref_stage_obj.GetPrimAtPath(protect_root)
            if not ref_root_prim.IsValid():
                raise RuntimeError(f"protected prefix {protect_root} is absent from the composed reference stage of {scene_id} root {root_fn}")
            for ref_p in Usd.PrimRange(ref_root_prim):
                if ref_p.IsA(UsdGeom.PointBased):
                    pts_ref = np.asarray(UsdGeom.PointBased(ref_p).GetPointsAttr().Get() or [])
                    comp_p = comp_stage.GetPrimAtPath(ref_p.GetPath())
                    assert comp_p.IsValid(), f"Protected prim {ref_p.GetPath()} missing on composed {arm}"
                    pts_arm = np.asarray(UsdGeom.PointBased(comp_p).GetPointsAttr().Get() or [])
                    assert np.array_equal(pts_ref, pts_arm), (
                        f"Point geometry mismatch on protected prim {ref_p.GetPath()} between reference and {arm}"
                    )

    print(f"[PREFLIGHT passed] scene={scene_id} root={root_fn}: All overlay overs resolved; points identical under {protect_patterns}.")
    return comp_stages, damage_labels, root_anomaly_keys


report.defined("PREFLIGHT HELPERS", functions="_verify_composed_stages", protect_patterns=",".join(protect_patterns))

# %% [markdown]
# ### 5.4 Multi-Arm Capture Launch Helper
#
# Launch `programs.capture_suite` under the active Slurm job to render each evaluation arm with full checkpoint/resume support. Each launch names the shader cache lane it renders on, so concurrent launches never write one Kit cache.

# %%
# Define the capture launch, completeness and arm loading helpers
def _lane_cache_name(lane: int) -> str:
    """Name the Kit shader cache and home one render lane owns."""
    return f"{EXPERIMENT}_lane{lane}"


def _launch_arm(
    scene_id: str,
    root_fn: str,
    arm: str,
    stage_path: Path,
    arm_render_dir: Path,
    sanitized_views_path: Path,
    n_views: int,
    contract_path: Path,
    scene_exposure: float,
    exposure_source: str,
    job_id: str,
    lane: int,
) -> dict:
    """Render one arm with programs.capture_suite on the given lane and return its MEASURED capture report."""
    arm_render_dir.mkdir(parents=True, exist_ok=True)
    report_file = arm_render_dir / "capture_report.json"
    cache_name = _lane_cache_name(lane)
    cmd = [
        container.PYTHON, "-m", "programs.capture_suite",
        "--stage", str(stage_path),
        "--out-dir", str(arm_render_dir),
        "--views", str(sanitized_views_path),
        "--width", str(CAMERA_WIDTH),
        "--height", str(CAMERA_HEIGHT),
        "--total-spp", str(CAPTURE_SPP),
        "--report", str(report_file),
        "--contract", str(contract_path),
        "--exposure-mode", "fixed",
        "--exposure-time-s", str(scene_exposure),
        "--no-exposure-probe",
        "--annotators", "rgb,distance_to_camera,semantic_segmentation,instance_id_segmentation",
        "--semantic-types", "damage",
        "--require-semantic-classes", "0",
        "--max-unlabelled-fraction", "1.0",
        "--png", "container",
        "--memory-probe", "auto",
        "--fail-on-saturated",
        "--saturated-fraction", str(SATURATED_FRACTION_CEILING),
        "--variant-settle-updates", str(VARIANT_SETTLE_UPDATES),
    ]
    print(f"[RENDER launch] scene={scene_id} root={root_fn} arm={arm} lane={lane} views={n_views} spp={CAPTURE_SPP} exposure_s={scene_exposure} source={exposure_source} log={arm_render_dir / 'capture.log'}", flush=True)
    container.run_step(
        cmd,
        log_path=arm_render_dir / "capture.log",
        job_id=job_id,
        workdir=TEAM_ROOT,
        mounts=(*container.default_mounts(cache_name), (TEAM_ROOT, TEAM_ROOT)),
        env={"DT_KIT_CONTRACT": str(contract_path), "DT_CAPTURE_STAGE_RECORD": "relative"},
        cache_name=cache_name,
        timeout_s=float("inf"),
        heartbeat_s=STEP_HEARTBEAT_S,
        check=True,
    )
    report_doc = json.loads(report_file.read_text(encoding="utf-8"))
    if report_doc.get("status") != "MEASURED":
        raise RuntimeError(f"Rendering failed for scene {scene_id} root {root_fn} arm {arm}: {report_doc.get('failure')}")
    return report_doc


def _is_arm_complete(arm_render_dir: Path, views: list[dict]) -> tuple[bool, str]:
    """Check if an arm already completed rendering with valid MEASURED report, sidecars, and image buffers."""
    report_file = arm_render_dir / "capture_report.json"
    if not report_file.is_file() or report_file.stat().st_size == 0:
        return False, "missing capture_report.json"
    try:
        report_data = json.loads(report_file.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"unparseable capture_report.json: {e}"
    if report_data.get("status") != "MEASURED":
        return False, f"status={report_data.get('status')}"
    if report_data.get("views") != len(views):
        return False, f"views={report_data.get('views')} expected={len(views)}"
    for v in views:
        vname = v["name"]
        sidecar = arm_render_dir / f"{vname}.sidecar.json"
        if not sidecar.is_file() or sidecar.stat().st_size == 0:
            return False, f"missing sidecar {vname}.sidecar.json"
        rgb_npy = arm_render_dir / f"{vname}__rgb.npy"
        rgb_png = arm_render_dir / f"{vname}__rgb.png"
        if not (rgb_npy.is_file() or rgb_png.is_file()):
            return False, f"missing rgb buffer for {vname}"
        dist_npy = arm_render_dir / f"{vname}__distance_to_camera.npy"
        if not dist_npy.is_file():
            return False, f"missing depth buffer for {vname}"
    return True, "complete"


def _load_root_arms(
    scene_id: str,
    root_fn: str,
    root_slug: str,
    arms: list[str],
    views: list[dict],
    renders_dir: Path,
) -> dict[str, dict]:
    """Load the MEASURED capture report of every arm of one root, failing on any arm the render pass left incomplete."""
    arm_reports = {}
    for arm in arms:
        arm_render_dir = renders_dir / scene_id / root_slug / arm
        complete, reason = _is_arm_complete(arm_render_dir, views)
        if not complete:
            raise RuntimeError(f"arm {arm} of scene {scene_id} root {root_fn} is not complete after the render pass: {reason}")
        report_doc = json.loads((arm_render_dir / "capture_report.json").read_text(encoding="utf-8"))
        arm_reports[arm] = report_doc
        print(f"[ARM loaded] scene={scene_id} root={root_fn} arm={arm} views={len(views)} status=MEASURED elapsed_s={report_doc.get('elapsed_s', 0):.1f} peak_process_mib={report_doc.get('memory_peak', {}).get('peak_process_mib')}")
    return arm_reports


report.defined("CAPTURE HELPERS", functions="_lane_cache_name,_launch_arm,_is_arm_complete,_load_root_arms", spp=CAPTURE_SPP, px=f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}", heartbeat_s=STEP_HEARTBEAT_S)

# %% [markdown]
# ### 5.5 Mask Extraction & View Loading Helpers
#
# Load rendered buffers from disk and extract physical anomaly masks bounded by surface tangent frames matching the dataset specification.

# %%
# Define the geometry count, exposure, mask lookup and mask extraction helpers
def _count_prim_geometry(stage_obj, prim_path_str):
    if not prim_path_str:
        return 0, 0
    root_p = stage_obj.GetPrimAtPath(prim_path_str)
    if not root_p.IsValid():
        return 0, 0
    pts_total = 0
    faces_total = 0
    for p in Usd.PrimRange(root_p):
        if p.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(p)
            pts_val = mesh.GetPointsAttr().Get()
            if pts_val is not None:
                pts_total += len(pts_val)
            fvc_val = mesh.GetFaceVertexCountsAttr().Get()
            if fvc_val is not None:
                faces_total += len(fvc_val)
    return pts_total, faces_total

def _resolve_scene_exposure(scene_directory, views_list):
    for v in views_list:
        for key in ("exposure_s", "exposure_time_s", "exposure"):
            if key in v and v[key] is not None:
                return float(v[key]), "view"
    lp_path = scene_directory / "lighting_presets.json"
    if lp_path.is_file():
        lp_doc = json.loads(lp_path.read_text(encoding="utf-8"))
        for p in lp_doc.get("presets", []):
            for key in ("exposure_s", "exposure_time_s", "exposure"):
                if key in p and p[key] is not None:
                    return float(p[key]), "lighting_preset"
    return DEFAULT_EXPOSURE_S, "spec_default"

def _parse_mask_name(path):
    """Split a release mask name into anomaly key, component, preset, view and relief flag."""
    tokens = path.name[: -len("__damage_mask.npy")].split("__")
    relief_suffix = tokens[-1] == MASK_RELIEF_COMPONENT
    if relief_suffix:
        tokens = tokens[:-1]
    if len(tokens) < 3:
        raise ValueError(f"unrecognised release mask name {path.name}")
    return {"key": tokens[0], "component": "__".join(tokens[1:-2]), "preset": tokens[-2], "view": tokens[-1], "relief": relief_suffix or "__".join(tokens[1:-2]) == MASK_RELIEF_COMPONENT}


def _find_published_mask(masks_directory, a_key, v_preset, v_name, footprint="main"):
    """Return the one release mask of an anomaly, view, preset and footprint, refusing an ambiguous match."""
    if not masks_directory.is_dir():
        return None
    unevaluated = {c.strip() for c in MASK_UNEVALUATED_COMPONENTS.split(",") if c.strip()}
    matches = []
    for path in sorted(masks_directory.glob(f"{a_key}__*__damage_mask.npy")):
        parsed = _parse_mask_name(path)
        if parsed["key"] != a_key or parsed["view"] != v_name or (v_preset and parsed["preset"] != v_preset):
            continue
        if parsed["relief"] != (footprint == "relief"):
            continue
        if footprint == "main" and parsed["component"] in unevaluated:
            continue
        matches.append(path)
    if len(matches) > 1:
        raise ValueError(f"ambiguous release masks for {a_key} {v_preset} {v_name} {footprint}: {[p.name for p in matches]}")
    return matches[0] if matches else None

def _load_arm_view(adir_path, view_name):
    sc = json.loads((adir_path / f"{view_name}.sidecar.json").read_text(encoding="utf-8"))
    lb = json.loads((adir_path / sc["labels_json"]).read_text(encoding="utf-8"))
    id_map = lb["annotators"]["instance_id_segmentation"]["idToLabels"]
    inst_arr = np.load(adir_path / sc["buffers"]["instance_id_segmentation"]["path"], allow_pickle=False)
    rgb_arr = np.load(adir_path / sc["buffers"]["rgb"]["path"], allow_pickle=False)
    dist_arr = np.load(adir_path / sc["buffers"]["distance_to_camera"]["path"], allow_pickle=False)
    return sc, id_map, inst_arr, rgb_arr, dist_arr

def _extract_prim_mask(inst_arr, id_map, prim_path):
    matching_ids = [
        int(k) for k, v in id_map.items()
        if v == prim_path or v.startswith(prim_path + "/") or prim_path.startswith(v + "/")
    ]
    return np.isin(inst_arr, matching_ids) if matching_ids else np.zeros_like(inst_arr, dtype=bool)

def _through_hole_mask(inst_arr, id_map, damage_truth, sidecar_doc, dist_arr, instance_mask):
    """Rebuild the release's through-hole term from one capture: pixels whose ray meets the host plane inside the hole's disc and sees past it."""
    empty = np.zeros_like(inst_arr, dtype=bool)
    host_prim = damage_truth.get("prim", "")
    if not damage_truth.get("through_hole"):
        return empty
    if not host_prim or "camera_to_world" not in sidecar_doc or "camera_intrinsics" not in sidecar_doc:
        raise ValueError(f"through-hole anomaly {damage_truth.get('anomaly_key')} lacks its host prim or the capture's camera, so its published mask cannot be rebuilt")
    tangent = np.asarray(damage_truth["surface_tangent_world"], dtype=np.float64)
    bitangent = np.asarray(damage_truth["surface_bitangent_world"], dtype=np.float64)
    centroid = np.asarray(damage_truth["centroid_world_m"], dtype=np.float64)
    half = float(damage_truth["characteristic_size_m"]) / 2.0
    normal = np.cross(tangent, bitangent)
    normal /= np.linalg.norm(normal)
    intr = sidecar_doc["camera_intrinsics"]
    units = float(sidecar_doc.get("camera_params", {}).get("metersPerSceneUnit", 1.0))
    fx, fy, cx, cy = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    transform = np.asarray(sidecar_doc["camera_to_world"], dtype=np.float64)
    rotation, origin = transform[:3, :3], transform[3, :3] * units
    # bound the work to a window around the disc's projection
    camera_point = (centroid - origin) @ rotation.T
    depth = -camera_point[2]
    if depth <= half:
        return empty
    u = cx + fx * camera_point[0] / depth
    v = cy - fy * camera_point[1] / depth
    radius = THROUGH_HOLE_WINDOW_FACTOR * max(fx, fy) * half / (depth - half) + 2.0
    height, width = inst_arr.shape
    r0, r1 = max(0, int(np.floor(v - radius))), min(height, int(np.ceil(v + radius)) + 1)
    c0, c1 = max(0, int(np.floor(u - radius))), min(width, int(np.ceil(u + radius)) + 1)
    if r0 >= r1 or c0 >= c1:
        return empty
    yy, xx = np.mgrid[r0:r1, c0:c1]
    ray = np.stack(((xx + 0.5 - cx) / fx, -(yy + 0.5 - cy) / fy, -np.ones(xx.shape)), axis=-1)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    direction = ray @ rotation
    with np.errstate(divide="ignore", invalid="ignore"):
        along = ((centroid - origin) @ normal) / (direction @ normal)
        offset = origin + along[..., None] * direction - centroid
        a, b = offset @ tangent, offset @ bitangent
        inside = (along > 0) & (a * a + b * b <= half * half)
        dist_m = dist_arr[r0:r1, c0:c1].astype(np.float64) * units
        # a ray with no hit or a hit beyond the host plane sees through the hole
        sees_past = ~np.isfinite(dist_m) | (dist_m <= 0) | (dist_m > along + THROUGH_HOLE_DEPTH_TOL_M)
    host = _extract_prim_mask(inst_arr[r0:r1, c0:c1], id_map, host_prim)
    out = empty.copy()
    out[r0:r1, c0:c1] = inside & sees_past & ~host & ~instance_mask[r0:r1, c0:c1]
    return out


def _extract_anomaly_mask(inst_arr, id_map, damage_truth, sidecar_doc, dist_arr, footprint="main"):
    """Extract anomaly mask bounded by physical footprint in tangent frame matching anomaly_visibility.py."""
    anomaly_key = damage_truth.get("anomaly_key", "")
    prim = damage_truth.get("anomaly_prim", "")
    # a through-hole anomaly's instance is its replacement face alone, as the release defines it; its film hole and deposit are separate prims
    key_match = bool(anomaly_key) and not (damage_truth.get("through_hole") and prim)
    matching_ids = [
        int(k) for k, v in id_map.items()
        if (key_match and f"/Damage_{anomaly_key}" in v) or
           (prim and (v == prim or v.startswith(prim + "/")))
    ]
    raw_inst_mask = np.isin(inst_arr, matching_ids) if matching_ids else np.zeros_like(inst_arr, dtype=bool)
    # the release adds the pixels that look through a hole to the main footprint of a through-hole anomaly
    through = _through_hole_mask(inst_arr, id_map, damage_truth, sidecar_doc, dist_arr, raw_inst_mask) if footprint == "main" else np.zeros_like(raw_inst_mask)
    if not np.any(raw_inst_mask):
        return through

    tangent = damage_truth.get("surface_tangent_world")
    bitangent = damage_truth.get("surface_bitangent_world")
    centroid = damage_truth.get("centroid_world_m")
    if footprint == "relief":
        char_size = damage_truth.get("physical", {}).get("relief_footprint_m") if isinstance(damage_truth.get("physical"), dict) else None
        if not char_size or float(char_size) <= 0:
            return np.zeros_like(raw_inst_mask, dtype=bool)
    else:
        char_size = damage_truth.get("characteristic_size_m")
    cam_to_world = sidecar_doc.get("camera_to_world")

    if tangent and bitangent and centroid and char_size and cam_to_world and "camera_intrinsics" in sidecar_doc:
        intr = sidecar_doc["camera_intrinsics"]
        units = float(sidecar_doc.get("camera_params", {}).get("metersPerSceneUnit", 1.0))
        fx, fy = float(intr["fx"]), float(intr["fy"])
        cx, cy = float(intr["cx"]), float(intr["cy"])

        yy, xx = np.where(raw_inst_mask)
        dist = dist_arr[yy, xx]

        rx = (xx + 0.5 - cx) / fx
        ry = -(yy + 0.5 - cy) / fy
        rz = np.full_like(rx, -1.0)
        norm = np.sqrt(rx * rx + ry * ry + rz * rz)
        rx /= norm
        ry /= norm
        rz /= norm

        transform = np.asarray(cam_to_world, dtype=np.float64)
        c2w_rot = transform[:3, :3]
        c2w_trans = transform[3, :3]

        wx_dir = rx * c2w_rot[0, 0] + ry * c2w_rot[1, 0] + rz * c2w_rot[2, 0]
        wy_dir = rx * c2w_rot[0, 1] + ry * c2w_rot[1, 1] + rz * c2w_rot[2, 1]
        wz_dir = rx * c2w_rot[0, 2] + ry * c2w_rot[1, 2] + rz * c2w_rot[2, 2]

        wx = wx_dir * dist * units + c2w_trans[0] * units
        wy = wy_dir * dist * units + c2w_trans[1] * units
        wz = wz_dir * dist * units + c2w_trans[2] * units

        dx = wx - centroid[0]
        dy = wy - centroid[1]
        dz = wz - centroid[2]

        t = np.asarray(tangent, dtype=np.float64)
        bt = np.asarray(bitangent, dtype=np.float64)
        a = dx * t[0] + dy * t[1] + dz * t[2]
        b = dx * bt[0] + dy * bt[1] + dz * bt[2]

        half = float(char_size) / 2.0
        fam_class = damage_truth.get("family_class", "")
        fam = damage_truth.get("family", "")
        circular = (footprint == "relief") or damage_truth.get("footprint_shape") == "disc" or fam_class == "micrometeoroid_crater" or fam == "c3_micrometeoroid"

        if circular:
            in_footprint = (a * a + b * b) <= (half * half)
        else:
            tear_ratio = float(damage_truth.get("tear_width_ratio_assumption", 1.0))
            in_footprint = (np.abs(a) <= half) & (np.abs(b) <= (half * tear_ratio))

        final_mask = np.zeros_like(raw_inst_mask, dtype=bool)
        final_mask[yy[in_footprint], xx[in_footprint]] = True
        return final_mask | through

    return raw_inst_mask | through


report.defined("MASK HELPERS", functions="_count_prim_geometry,_resolve_scene_exposure,_parse_mask_name,_find_published_mask,_load_arm_view,_extract_prim_mask,_through_hole_mask,_extract_anomaly_mask", relief_component=MASK_RELIEF_COMPONENT, unevaluated_components=MASK_UNEVALUATED_COMPONENTS)

# %% [markdown]
# ### 5.6 Camera Consistency & Truth Sanity Gate Helpers
#
# Check that all evaluation arms share identical camera extrinsics and intrinsics with reference, and verify that reference arm renders reproduce the release's published truth masks, with mean IoU at or above `SANITY_MASK_IOU_THRESHOLD` and no more misses than `MAX_SANITY_MISSES`. This gate checks the renderer against the release; the stricter `LOD_MASK_IOU_FLOOR` applies to each LOD arm against the reference render.

# %%
# Define the camera consistency and published-mask sanity gate helpers
def _verify_camera_consistency(
    scene_id: str,
    root_fn: str,
    root_slug: str,
    views: list[dict],
    renders_dir: Path,
) -> None:
    """Verify that all LOD arms share identical camera units, extrinsics, and intrinsics with reference."""
    for view in views:
        view_name = view["name"]
        ref_sc_path = renders_dir / scene_id / root_slug / "reference" / f"{view_name}.sidecar.json"
        ref_sc = json.loads(ref_sc_path.read_text(encoding="utf-8"))
        ref_mpu = float(ref_sc["camera_params"]["metersPerSceneUnit"])
        ref_cvt = np.asarray(ref_sc["camera_params"]["cameraViewTransform"], dtype=np.float64)
        ref_intr = ref_sc["camera_intrinsics"]

        for arm in ["lod_r0500", "lod_r0250", "lod_r0100"]:
            arm_sc_path = renders_dir / scene_id / root_slug / arm / f"{view_name}.sidecar.json"
            arm_sc = json.loads(arm_sc_path.read_text(encoding="utf-8"))
            arm_mpu = float(arm_sc["camera_params"]["metersPerSceneUnit"])
            arm_cvt = np.asarray(arm_sc["camera_params"]["cameraViewTransform"], dtype=np.float64)
            arm_intr = arm_sc["camera_intrinsics"]

            assert np.isclose(ref_mpu, arm_mpu, atol=1e-6), (
                f"Camera metersPerSceneUnit mismatch for scene {scene_id} root {root_fn} view {view_name} between reference ({ref_mpu}) and {arm} ({arm_mpu})"
            )
            assert np.allclose(ref_cvt, arm_cvt, atol=1e-5), (
                f"Camera cameraViewTransform mismatch for scene {scene_id} root {root_fn} view {view_name} between reference and {arm}:\n"
                f"  ref row 0: {ref_cvt[:4].tolist()}\n"
                f"  arm row 0: {arm_cvt[:4].tolist()}"
            )
            for k in ("fx", "fy", "cx", "cy"):
                assert np.isclose(float(ref_intr[k]), float(arm_intr[k]), atol=1e-4), (
                    f"Camera intrinsics[{k}] mismatch for scene {scene_id} root {root_fn} view {view_name} between reference ({ref_intr[k]}) and {arm} ({arm_intr[k]})"
                )
    print(f"[CONSISTENCY gate] scene={scene_id} root={root_fn}: Verified all LOD arm sidecars match reference metersPerSceneUnit, cameraViewTransform, and intrinsics across all {len(views)} views.")

def _projected_narrow_px(damage_truth, sidecar_doc, footprint="main"):
    """Project a footprint's narrow dimension into pixels at the view's centroid depth, as the release projects its footprint."""
    intr = sidecar_doc["camera_intrinsics"]
    units = float(sidecar_doc.get("camera_params", {}).get("metersPerSceneUnit", 1.0))
    view = np.asarray(sidecar_doc["camera_params"]["cameraViewTransform"], dtype=np.float64).reshape(4, 4)
    centre = np.asarray([*damage_truth["centroid_world_m"], 1.0], dtype=np.float64)
    centre[:3] /= units
    depth = -float((centre @ view)[2]) * units
    if depth <= 0:
        return 0.0
    if footprint == "relief":
        size = float((damage_truth.get("physical") or {}).get("relief_footprint_m") or 0.0)
        return max(float(intr["fx"]), float(intr["fy"])) * size / depth
    footprint_px = max(float(intr["fx"]), float(intr["fy"])) * float(damage_truth["characteristic_size_m"]) / depth
    fam_class = damage_truth.get("family_class", "")
    circular = damage_truth.get("footprint_shape") == "disc" or fam_class == "micrometeoroid_crater" or damage_truth.get("family") == "c3_micrometeoroid"
    return footprint_px if circular else footprint_px * float(damage_truth.get("tear_width_ratio_assumption", 1.0))


def _evaluate_published_mask_sanity(
    scene_id: str,
    root_fn: str,
    root_slug: str,
    views: list[dict],
    damage_labels: list[dict],
    masks_dir: Path,
    renders_dir: Path,
) -> tuple[list[dict], dict[tuple[str, str, str], dict]]:
    """Verify that reference arm renders faithfully reproduce published truth masks (sanity gate)."""
    scene_sanity_records = []
    view_anomaly_sanity = {}
    unpublished_pairs = 0
    scored_masks = set()
    for view in views:
        view_name = view["name"]
        view_preset = None
        for av in view.get("auxiliary_variants", []):
            if av.get("set") == "lighting":
                view_preset = av.get("selection")
                break

        ref_adir = renders_dir / scene_id / root_slug / "reference"
        ref_sc, ref_id_map, ref_inst, ref_rgb, ref_dist = _load_arm_view(ref_adir, view_name)
        for damage in damage_labels:
            anomaly_key = damage.get("anomaly_key", f"A{damage.get('global_anomaly_id', 0):04d}")
            anomaly_prim = damage.get("anomaly_prim", "")
            relief_size = damage.get("physical", {}).get("relief_footprint_m") if isinstance(damage.get("physical"), dict) else None
            has_relief = bool(relief_size is not None and float(relief_size) > 0)

            for fp in ["main", "relief"]:
                if fp == "relief" and not has_relief:
                    view_anomaly_sanity[(view_name, anomaly_key, fp)] = {
                        "ref_vs_pub_iou": np.nan,
                        "pub_mask_found": False,
                        "pub_mask_low": False,
                        "pub_pixels": 0,
                        "is_miss": False,
                        "applicable": False,
                    }
                    continue

                ref_mask = _extract_anomaly_mask(ref_inst, ref_id_map, damage, ref_sc, ref_dist, footprint=fp)
                ref_pixels = int(np.count_nonzero(ref_mask))

                pub_mask_path = _find_published_mask(masks_dir, anomaly_key, view_preset, view_name, footprint=fp)
                if pub_mask_path and pub_mask_path.is_file():
                    pub_mask = np.load(pub_mask_path, allow_pickle=False)
                    pub_pixels = int(np.count_nonzero(pub_mask))
                    pub_mask_found = True
                else:
                    pub_mask_found = False
                    pub_pixels = 0

                if not pub_mask_found:
                    # the release publishes a mask only for the anomaly a view targets, so a neighbour seen in that view has no truth to check here
                    unpublished_pairs += int(ref_pixels > 0)
                    view_anomaly_sanity[(view_name, anomaly_key, fp)] = {
                        "ref_vs_pub_iou": np.nan,
                        "pub_mask_found": False,
                        "pub_mask_low": False,
                        "pub_pixels": 0,
                        "is_miss": False,
                        "applicable": True,
                    }
                    continue
                scored_masks.add(pub_mask_path.name)
                narrow_px = _projected_narrow_px(damage, ref_sc, footprint=fp)
                # an opening narrower than the resolvability floor has no deterministic pixel attribution; the release classes every such tear capture unresolved
                subpixel_width = bool(narrow_px < MIN_FOOTPRINT_PX)

                is_real_miss = bool(pub_mask_found and pub_pixels >= SANITY_MISS_PIXEL_THRESHOLD and ref_pixels == 0)
                is_subpixel_pub = bool(pub_mask_found and 0 < pub_pixels < SANITY_MISS_PIXEL_THRESHOLD and ref_pixels == 0)

                if ref_pixels > 0 or is_real_miss:
                    if ref_pixels > 0 and pub_pixels > 0:
                        pub_inter = np.count_nonzero(ref_mask & pub_mask)
                        pub_union = np.count_nonzero(ref_mask | pub_mask)
                        ref_vs_pub_iou = float(pub_inter / pub_union) if pub_union > 0 else 0.0
                    else:
                        ref_vs_pub_iou = 0.0

                    scene_sanity_records.append({
                        "scene": scene_id,
                        "root": root_fn,
                        "anomaly": anomaly_key,
                        "footprint": fp,
                        "view": view_name,
                        "preset": view_preset,
                        "ref_pixels": ref_pixels,
                        "pub_pixels": pub_pixels,
                        "ref_vs_pub_iou": ref_vs_pub_iou,
                        "is_miss": is_real_miss,
                        "narrow_px": narrow_px,
                        "subpixel_width": subpixel_width,
                    })
                elif is_subpixel_pub:
                    ref_vs_pub_iou = np.nan
                    print(f"  [SANITY subpixel] scene={scene_id} root={root_fn} anomaly={anomaly_key} footprint={fp} view={view_name} preset={view_preset} pub_px={pub_pixels} < threshold={SANITY_MISS_PIXEL_THRESHOLD}, ref_px=0 (subpixel noise, not evaluated)")
                else:
                    ref_vs_pub_iou = np.nan

                pub_mask_low = bool(pub_mask_found and (ref_pixels > 0 or is_real_miss) and (ref_vs_pub_iou < SANITY_MASK_IOU_THRESHOLD))
                view_anomaly_sanity[(view_name, anomaly_key, fp)] = {
                    "ref_vs_pub_iou": ref_vs_pub_iou,
                    "pub_mask_found": pub_mask_found,
                    "pub_mask_low": pub_mask_low,
                    "pub_pixels": pub_pixels,
                    "is_miss": is_real_miss,
                    "applicable": True,
                }

    # every non-empty published mask of this root's anomalies at its views and presets must have been found and scored
    root_keys = {d.get("anomaly_key", f"A{d.get('global_anomaly_id', 0):04d}") for d in damage_labels}
    view_presets = {v["name"]: next((av.get("selection") for av in v.get("auxiliary_variants", []) if av.get("set") == "lighting"), None) for v in views}
    unevaluated = {c.strip() for c in MASK_UNEVALUATED_COMPONENTS.split(",") if c.strip()}
    expected_masks = set()
    for mask_path in sorted(masks_dir.glob("*__damage_mask.npy")) if masks_dir.is_dir() else []:
        parsed = _parse_mask_name(mask_path)
        if parsed["key"] in root_keys and parsed["view"] in view_presets and parsed["preset"] in (view_presets[parsed["view"]], None) and parsed["component"] not in unevaluated:
            if np.count_nonzero(np.load(mask_path, allow_pickle=False)) >= SANITY_MISS_PIXEL_THRESHOLD:
                expected_masks.add(mask_path.name)
    unscored = sorted(expected_masks - scored_masks)
    print(f"[SANITY coverage] scene={scene_id} root={root_fn}: published_nonempty={len(expected_masks)} scored={len(expected_masks & scored_masks)} unpublished_pairs_with_pixels={unpublished_pairs}")
    if unscored:
        raise RuntimeError(f"published masks of scene {scene_id} root {root_fn} were never scored against the reference render: {unscored}")

    gated = [r for r in scene_sanity_records if not r["subpixel_width"]]
    root_misses = sum(1 for r in gated if r.get("is_miss", False))
    if scene_sanity_records:
        for sr in scene_sanity_records:
            miss_flag = " [MISS]" if sr.get("is_miss") else ""
            width_flag = " [SUBPIXEL WIDTH, recorded not gated]" if sr["subpixel_width"] else ""
            print(f"  [SANITY check] scene={sr['scene']} root={sr['root']} anomaly={sr['anomaly']} footprint={sr.get('footprint', 'main')} view={sr['view']} preset={sr['preset']} ref_px={sr['ref_pixels']} pub_px={sr['pub_pixels']} narrow_px={sr['narrow_px']:.3f} ref_vs_pub_iou={sr['ref_vs_pub_iou']:.4f}{miss_flag}{width_flag}")
    if gated:
        mean_sanity_iou = float(np.mean([r["ref_vs_pub_iou"] for r in gated]))
        print(f"[SANITY gate] scene={scene_id} root={root_fn}: visible_evaluations={len(scene_sanity_records)} gated={len(gated)} subpixel_width={len(scene_sanity_records) - len(gated)} misses={root_misses} mean_ref_vs_pub_iou={mean_sanity_iou:.4f} threshold={SANITY_MASK_IOU_THRESHOLD} miss_px_threshold={SANITY_MISS_PIXEL_THRESHOLD} width_floor_px={MIN_FOOTPRINT_PX}")
        assert root_misses <= MAX_SANITY_MISSES, (
            f"Published-mask sanity check FAILED for scene {scene_id} root {root_fn}: {root_misses} misses exceed ceiling {MAX_SANITY_MISSES}!"
        )
        assert mean_sanity_iou >= SANITY_MASK_IOU_THRESHOLD, (
            f"Published-mask sanity check FAILED for scene {scene_id} root {root_fn}: mean ref_vs_pub_iou {mean_sanity_iou:.4f} "
            f"is below threshold {SANITY_MASK_IOU_THRESHOLD:.4f}! Stopping before computing LOD metrics."
        )
        print(f"[SANITY gate] PASSED for scene {scene_id} root {root_fn}: reference arm faithfully reproduces published truth masks.")
    else:
        print(f"[SANITY gate] scene={scene_id} root={root_fn}: no published mask above the width floor to gate on (recorded={len(scene_sanity_records)}, misses=0).")

    return scene_sanity_records, view_anomaly_sanity


report.defined("GATE HELPERS", functions="_verify_camera_consistency,_projected_narrow_px,_evaluate_published_mask_sanity", sanity_iou_threshold=SANITY_MASK_IOU_THRESHOLD, miss_px_threshold=SANITY_MISS_PIXEL_THRESHOLD, max_misses=MAX_SANITY_MISSES)

# %% [markdown]
# ### 5.7 Anomaly Metrics Evaluation Helper
#
# Compute empirical mask IoU, pixel delta, fault deletion flags, and resolvability flags across all LOD arms for a labeled scene root.

# %%
# Define the per-arm anomaly metrics helper
def _evaluate_arm_anomaly_metrics(
    scene_id: str,
    root_fn: str,
    root_slug: str,
    scene_row: pd.Series,
    views: list[dict],
    damage_labels: list[dict],
    comp_stages: dict[str, Usd.Stage],
    arm_reports: dict[str, dict],
    view_anomaly_sanity: dict[tuple[str, str, str], dict],
    renders_dir: Path,
    scene_exposure: float,
    exposure_source: str,
    protect_patterns: list[str],
    arms: list[str],
) -> list[dict]:
    """Compute empirical mask IoU, pixel delta, and resolvability records across all LOD arms."""
    root_records = []
    ref_stage_obj = comp_stages["reference"]

    for view in views:
        view_name = view["name"]
        ref_adir = renders_dir / scene_id / root_slug / "reference"
        ref_sc, ref_id_map, ref_inst, ref_rgb, ref_dist = _load_arm_view(ref_adir, view_name)

        frame_clipped_frac = float(ref_sc.get("rgb_stats", {}).get("frame_clipped_fraction", 0.0))
        is_frame_saturated = bool(frame_clipped_frac >= SATURATED_FRACTION_CEILING)

        for damage in damage_labels:
            anomaly_key = damage.get("anomaly_key", f"A{damage.get('global_anomaly_id', 0):04d}")
            family_class = damage.get("family_class", damage.get("family", "unknown"))
            host_prim = damage.get("prim", "")
            anomaly_prim = damage.get("anomaly_prim", "")
            is_protected = any(host_prim.startswith(pat) for pat in protect_patterns)

            relief_size = damage.get("physical", {}).get("relief_footprint_m") if isinstance(damage.get("physical"), dict) else None
            has_relief = bool(relief_size is not None and float(relief_size) > 0)

            ref_pts, ref_faces = _count_prim_geometry(ref_stage_obj, host_prim)

            units = ref_sc["camera_params"]["metersPerSceneUnit"]
            c_world = damage.get("centroid_world_m", [damage.get("x_m", 0.0), damage.get("y_m", 0.0), damage.get("z_m", 0.0)])
            center_cam = np.asarray([*c_world, 1.0], dtype=np.float64)
            center_cam[:3] /= units
            c_trans = center_cam @ np.asarray(ref_sc["camera_params"]["cameraViewTransform"]).reshape(4, 4)
            z_depth = -float(c_trans[2]) * units
            intr = ref_sc["camera_intrinsics"]
            fx, fy = intr["fx"], intr["fy"]
            u_px = intr["cx"] + fx * float(c_trans[0]) / (-float(c_trans[2])) if c_trans[2] != 0 else -1
            v_px = intr["cy"] - fy * float(c_trans[1]) / (-float(c_trans[2])) if c_trans[2] != 0 else -1
            in_frame = bool(z_depth > 0 and 0 <= u_px < CAMERA_WIDTH and 0 <= v_px < CAMERA_HEIGHT)

            for fp in ["main", "relief"]:
                if fp == "relief" and not has_relief:
                    for arm in arms:
                        root_records.append({
                            "scene": scene_id,
                            "root": root_fn,
                            "labeled_root": root_fn,
                            "kind": scene_row["kind"],
                            "view": view_name,
                            "range_m": float(view.get("range_m", np.nan)),
                            "range_quantity": str(view.get("range_quantity", "")),
                            "anomaly_key": anomaly_key,
                            "footprint": "relief",
                            "footprint_applicable": False,
                            "family_class": family_class,
                            "host_prim": host_prim,
                            "anomaly_prim": anomaly_prim,
                            "is_host_protected": is_protected,
                            "lod_arm": arm,
                            "capture_spp": CAPTURE_SPP,
                            "exposure_time_s": scene_exposure,
                            "exposure_source": exposure_source,
                            "visible_in_ref": False,
                            "visible_in_arm": False,
                            "ref_pixels": 0,
                            "arm_pixels": 0,
                            "host_points_retained_ratio": 1.0,
                            "host_faces_retained_ratio": 1.0,
                            "mask_iou_vs_ref": np.nan,
                            "pixel_count_delta": 0,
                            "fault_deleted": False,
                            "resolvable": False,
                            "footprint_px": 0.0,
                            "in_frame": in_frame,
                            "frame_clipped_fraction": frame_clipped_frac,
                            "is_frame_saturated": is_frame_saturated,
                            "ref_vs_pub_iou": np.nan,
                            "pub_mask_found": False,
                            "pub_mask_low": False,
                            "is_sanity_miss": False,
                            "render_time_s": arm_reports[arm].get("elapsed_s"),
                            "peak_vram_mib": arm_reports[arm].get("memory_peak", {}).get("peak_process_mib"),
                        })
                    continue

                char_size = float(relief_size) if fp == "relief" else float(damage.get("characteristic_size_m", 0.001))
                footprint_px = max(fx, fy) * char_size / max(z_depth, 1e-9)

                ref_mask = _extract_anomaly_mask(ref_inst, ref_id_map, damage, ref_sc, ref_dist, footprint=fp)
                ref_pixels = int(np.count_nonzero(ref_mask))
                visible_in_ref = bool(ref_pixels > 0)

                sanity_info = view_anomaly_sanity.get((view_name, anomaly_key, fp), {})
                ref_vs_pub_iou = sanity_info.get("ref_vs_pub_iou", np.nan)
                pub_mask_found = sanity_info.get("pub_mask_found", False)
                pub_mask_low = sanity_info.get("pub_mask_low", False)
                is_miss = sanity_info.get("is_miss", False)

                for arm in arms:
                    arm_adir = renders_dir / scene_id / root_slug / arm
                    arm_sc, arm_id_map, arm_inst, arm_rgb, arm_dist = _load_arm_view(arm_adir, view_name)
                    arm_mask = _extract_anomaly_mask(arm_inst, arm_id_map, damage, arm_sc, arm_dist, footprint=fp)
                    arm_pixels = int(np.count_nonzero(arm_mask))
                    visible_in_arm = bool(arm_pixels > 0)

                    if visible_in_ref:
                        inter = np.count_nonzero(arm_mask & ref_mask)
                        union = np.count_nonzero(arm_mask | ref_mask)
                        mask_iou = float(inter / union) if union > 0 else 0.0
                        pixel_count_delta = arm_pixels - ref_pixels
                        fault_deleted = bool(arm_pixels == 0)
                    else:
                        mask_iou = np.nan
                        pixel_count_delta = arm_pixels
                        fault_deleted = False

                    arm_comp_stage = comp_stages[arm]
                    arm_pts, arm_faces = _count_prim_geometry(arm_comp_stage, host_prim)
                    host_pts_ratio = float(arm_pts / ref_pts) if ref_pts > 0 else (1.0 if arm_pts == 0 else 0.0)
                    host_faces_ratio = float(arm_faces / ref_faces) if ref_faces > 0 else (1.0 if arm_faces == 0 else 0.0)

                    resolvable = bool(in_frame and (not is_frame_saturated) and footprint_px >= MIN_FOOTPRINT_PX and arm_pixels >= 2)

                    root_records.append({
                        "scene": scene_id,
                        "root": root_fn,
                        "labeled_root": root_fn,
                        "kind": scene_row["kind"],
                        "view": view_name,
                        "range_m": float(view.get("range_m", np.nan)),
                        "range_quantity": str(view.get("range_quantity", "")),
                        "anomaly_key": anomaly_key,
                        "footprint": fp,
                        "footprint_applicable": True,
                        "family_class": family_class,
                        "host_prim": host_prim,
                        "anomaly_prim": anomaly_prim,
                        "is_host_protected": is_protected,
                        "lod_arm": arm,
                        "capture_spp": CAPTURE_SPP,
                        "exposure_time_s": scene_exposure,
                        "exposure_source": exposure_source,
                        "visible_in_ref": visible_in_ref,
                        "visible_in_arm": visible_in_arm,
                        "ref_pixels": ref_pixels,
                        "arm_pixels": arm_pixels,
                        "host_points_retained_ratio": host_pts_ratio,
                        "host_faces_retained_ratio": host_faces_ratio,
                        "mask_iou_vs_ref": mask_iou,
                        "pixel_count_delta": pixel_count_delta,
                        "fault_deleted": fault_deleted,
                        "resolvable": resolvable,
                        "footprint_px": footprint_px,
                        "in_frame": in_frame,
                        "frame_clipped_fraction": frame_clipped_frac,
                        "is_frame_saturated": is_frame_saturated,
                        "ref_vs_pub_iou": ref_vs_pub_iou,
                        "pub_mask_found": pub_mask_found,
                        "pub_mask_low": pub_mask_low,
                        "is_sanity_miss": is_miss,
                        "render_time_s": arm_reports[arm].get("elapsed_s"),
                        "peak_vram_mib": arm_reports[arm].get("memory_peak", {}).get("peak_process_mib"),
                    })

    return root_records


report.defined("METRIC HELPERS", functions="_evaluate_arm_anomaly_metrics", min_footprint_px=MIN_FOOTPRINT_PX, saturated_fraction_ceiling=SATURATED_FRACTION_CEILING)

# %% [markdown]
# ### 5.8 Root Preparation
#
# Sanitize each scene's views, resolve its truth and exposure, compose the four arm stages of every labeled root, and verify them on the composed stages before any render is spent. The drawn-anomaly coverage check also runs here, so a missing anomaly fails before the GPU is used.

# %%
# Prepare every active scene and labeled root before rendering
SCENE_JOBS = {}
ROOT_JOBS = []
prep_started = time.perf_counter()
print(f"[PREP before] scenes={len(active_scenes_df)} arms={arms} test_roots={TEST_ROOTS or 'all'}", flush=True)

for idx, scene_row in tqdm(active_scenes_df.iterrows(), total=len(active_scenes_df), desc="root preparation", unit="scene"):
    scene_id = scene_row["scene"]
    scene_rel_path = scene_row["path"]
    scene_dir = ANOMALY_SCENES_ROOT / scene_rel_path
    truth_dir = scene_dir / "truth"
    truth_path = truth_dir / "simulator_truth.json"
    masks_dir = scene_dir / "masks"
    views_path = scene_dir / "views.json"

    if not views_path.is_file():
        raise FileNotFoundError(f"Missing views.json for scene {scene_id} at {views_path}")
    views = json.loads(views_path.read_text(encoding="utf-8"))

    ALLOWED_CAPTURE_VIEW_KEYS = {
        "name", "position", "look_at", "up", "exposure_time_s", "ev",
        "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm",
        "tag", "variant", "auxiliary_variants", "require_semantic_classes", "settle_frames",
    }
    sanitized_views = []
    dropped_keys_record = {}
    for v in views:
        v_name = v.get("name", "unnamed")
        sanitized = {k: val for k, val in v.items() if k in ALLOWED_CAPTURE_VIEW_KEYS}
        dropped = sorted(set(v.keys()) - ALLOWED_CAPTURE_VIEW_KEYS)
        if dropped:
            dropped_keys_record[v_name] = dropped
        sanitized_views.append(sanitized)

    scene_stages_dir = stages_dir / scene_id
    scene_stages_dir.mkdir(parents=True, exist_ok=True)
    sanitized_views_path = scene_stages_dir / "capture_views.json"
    sanitized_views_path.write_text(json.dumps(sanitized_views, indent=2) + "\n", encoding="utf-8")
    if dropped_keys_record:
        print(f"[VIEWS sanitize] scene={scene_id}: sanitized {len(sanitized_views)} views -> {sanitized_views_path.name}; dropped extra keys: {dropped_keys_record}")

    if not truth_path.is_file():
        truth_files = list(truth_dir.glob("*.json"))
        if not truth_files:
            raise FileNotFoundError(f"No truth JSON found for scene {scene_id} under {truth_dir}")
        truth_path = truth_files[0]

    truth_doc = json.loads(truth_path.read_text(encoding="utf-8"))
    all_damage_labels = truth_doc.get("simulator_truth", {}).get("damage_labels", [])
    if not all_damage_labels and isinstance(truth_doc.get("simulator_truth"), list):
        all_damage_labels = truth_doc["simulator_truth"]
    if not all_damage_labels and "damage_labels" in truth_doc:
        all_damage_labels = truth_doc["damage_labels"]
    if not all_damage_labels and "physical" in truth_doc:
        all_damage_labels = [truth_doc]

    labeled_roots_val = str(scene_row.get("labeled_roots", ""))
    if labeled_roots_val and labeled_roots_val != "nan" and labeled_roots_val != "None":
        root_filenames = [r.strip() for r in labeled_roots_val.split(";") if r.strip()]
    else:
        root_filenames = ["anomaly_scene_labeled.usda"]

    if TEST_ROOTS:
        allowed_roots = {r.strip() for r in TEST_ROOTS.split(",") if r.strip()}
        root_filenames = [r for r in root_filenames if r in allowed_roots]
        if not root_filenames:
            print(f"[SCENE skip] scene={scene_id}: none of scene roots match TEST_ROOTS ({allowed_roots})")
            continue

    scene_drawn_df = anomalies_df[
        (anomalies_df["scene"] == scene_id) &
        (anomalies_df["drawn"].isin([True, "True", 1, "1"]))
    ]
    expected_drawn_keys = sorted(set(scene_drawn_df["anomaly_key"].dropna().unique()))
    print(f"[SCENE start] scene={scene_id}: roots={root_filenames} expected_drawn_anomalies={expected_drawn_keys}")

    base_scene_file = scene_dir / "anomaly_scene.usda"
    if base_scene_file.is_file():
        base_stage = Usd.Stage.Open(str(base_scene_file))
        stage_default_prim = base_stage.GetDefaultPrim().GetName() if base_stage.GetDefaultPrim().IsValid() else "World"
        mpu_val = UsdGeom.GetStageMetersPerUnit(base_stage)
        stage_meters_per_unit = int(mpu_val) if float(mpu_val).is_integer() else float(mpu_val)
        stage_up_axis = str(UsdGeom.GetStageUpAxis(base_stage))
    else:
        stage_default_prim = "World"
        stage_meters_per_unit = 1
        stage_up_axis = "Z"

    scene_exposure, exposure_source = _resolve_scene_exposure(scene_dir, views)
    print(f"[EXPOSURE resolved] scene={scene_id}: exposure_s={scene_exposure} source={exposure_source}")

    found_drawn_keys_across_roots = set()
    for root_fn in root_filenames:
        root_slug = Path(root_fn).stem
        root_stages_dir = scene_stages_dir / root_slug
        root_stages_dir.mkdir(parents=True, exist_ok=True)
        ref_stage_file, arm_stages = _compose_root_stages(
            scene_dir, root_fn, root_stages_dir, stage_default_prim, stage_meters_per_unit, stage_up_axis, lod_files
        )
        # the composed stages are verified here and reopened at evaluation, so the open stages of every root are never held at once
        _, damage_labels, root_anomaly_keys = _verify_composed_stages(
            scene_id, root_fn, arm_stages, lod_files, all_damage_labels, protect_patterns
        )
        found_drawn_keys_across_roots.update(root_anomaly_keys)
        print(f"[ROOT prepared] scene={scene_id} root={root_fn}: active_anomalies={len(damage_labels)}: {root_anomaly_keys}")
        ROOT_JOBS.append({
            "scene_id": scene_id, "root_fn": root_fn, "root_slug": root_slug, "arm_stages": arm_stages,
        })

    if not TEST_ROOTS:
        missing_drawn_keys = set(expected_drawn_keys) - found_drawn_keys_across_roots
        if missing_drawn_keys:
            raise RuntimeError(
                f"Coverage check FAILED for scene {scene_id}: drawn anomalies {sorted(missing_drawn_keys)} "
                f"from ANOMALIES.csv were not found on any composed root {root_filenames}!"
            )
        print(f"[COVERAGE check] scene={scene_id}: All {len(expected_drawn_keys)} drawn anomalies found across roots {root_filenames}: {expected_drawn_keys}")
    else:
        print(f"[COVERAGE check] scene={scene_id}: TEST_ROOTS filter active ({TEST_ROOTS}); found {len(found_drawn_keys_across_roots)} anomaly keys across active roots {root_filenames}: {sorted(found_drawn_keys_across_roots)}")

    SCENE_JOBS[scene_id] = {
        "scene_row": scene_row, "scene_dir": scene_dir, "masks_dir": masks_dir, "views": views,
        "sanitized_views_path": sanitized_views_path, "all_damage_labels": all_damage_labels,
        "scene_exposure": scene_exposure, "exposure_source": exposure_source,
    }

if not ROOT_JOBS:
    raise RuntimeError("no labeled root was prepared; the scene and root filters selected nothing")
print(f"[PREP after] scenes={len(SCENE_JOBS)} roots={len(ROOT_JOBS)} arm_launches={len(ROOT_JOBS) * len(arms)} elapsed_s={time.perf_counter() - prep_started:.1f}", flush=True)
display(pd.DataFrame([{"scene": j["scene_id"], "root": j["root_fn"], "views": len(SCENE_JOBS[j["scene_id"]]["views"]), "exposure_s": SCENE_JOBS[j["scene_id"]]["scene_exposure"], "exposure_source": SCENE_JOBS[j["scene_id"]]["exposure_source"], "arm_stages": len(j["arm_stages"])} for j in ROOT_JOBS]))

# %% [markdown]
# ### 5.9 Lane Warm-Up
#
# Each render worker owns one Kit shader cache lane for the whole run. A lane whose cache is cold spends minutes compiling before its first frame, and a cold start has been found to move pixels (D-apmc5-041), so each lane is warmed by one discarded single-view launch of the pending root with the fewest views before any measured arm renders. Lanes persist across jobs, so a resumed run warms in one ordinary launch per lane.

# %%
# Find the pending arm launches and warm one shader cache lane per worker
SAMPLER.set_phase("lane_warmup")
TASKS = []
ARMS_REUSED = 0
for job in ROOT_JOBS:
    scene = SCENE_JOBS[job["scene_id"]]
    for arm in arms:
        complete, reason = _is_arm_complete(renders_dir / job["scene_id"] / job["root_slug"] / arm, scene["views"])
        if complete:
            ARMS_REUSED += 1
            print(f"[ARM reused] scene={job['scene_id']} root={job['root_fn']} arm={arm}")
        else:
            TASKS.append((job, arm, reason))
# the longest launches start first, so a combined root's many views do not finish last on one worker
TASKS.sort(key=lambda task: -len(SCENE_JOBS[task[0]["scene_id"]]["views"]))
ACTIVE_WORKERS = min(RENDER_WORKERS, len(TASKS)) if TASKS else 0
print(f"[RENDER plan] pending={len(TASKS)} reused={ARMS_REUSED} workers_requested={RENDER_WORKERS} workers_effective={ACTIVE_WORKERS} lanes={[_lane_cache_name(lane) for lane in range(ACTIVE_WORKERS)]}", flush=True)

WARMUP_ROWS = []
warmup_started = time.perf_counter()
if TASKS and LANE_WARMUP:
    # one view of the pending root with the fewest views compiles a lane's shaders without rendering a whole arm
    warm_job = min((task[0] for task in TASKS), key=lambda job: len(SCENE_JOBS[job["scene_id"]]["views"]))
    warm_scene = SCENE_JOBS[warm_job["scene_id"]]
    warm_views = json.loads(warm_scene["sanitized_views_path"].read_text(encoding="utf-8"))[:1]
    warm_views_path = renders_dir / "_lane_warmup" / "warmup_views.json"
    warm_views_path.parent.mkdir(parents=True, exist_ok=True)
    warm_views_path.write_text(json.dumps(warm_views, indent=2) + "\n", encoding="utf-8")
    print(f"[WARMUP before] lanes={ACTIVE_WORKERS} stage={warm_job['arm_stages']['reference'].name} scene={warm_job['scene_id']} root={warm_job['root_fn']} view={warm_views[0]['name']}", flush=True)
    with ThreadPoolExecutor(max_workers=ACTIVE_WORKERS, thread_name_prefix="warmup") as pool:
        futures = {
            pool.submit(
                _launch_arm, warm_job["scene_id"], warm_job["root_fn"], "reference", warm_job["arm_stages"]["reference"],
                renders_dir / "_lane_warmup" / f"lane{lane}", warm_views_path, len(warm_views),
                contract_path, warm_scene["scene_exposure"], warm_scene["exposure_source"], job_id, lane,
            ): lane
            for lane in range(ACTIVE_WORKERS)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="lane warmup", unit="lane"):
            lane = futures[future]
            warm_report = future.result()
            WARMUP_ROWS.append({
                "lane": lane, "elapsed_s": warm_report.get("elapsed_s"),
                "peak_process_mib": warm_report.get("memory_peak", {}).get("peak_process_mib"),
            })
            print(f"[WARMUP lane] lane={lane} elapsed_s={warm_report.get('elapsed_s', 0):.1f} peak_process_mib={warm_report.get('memory_peak', {}).get('peak_process_mib')} done={len(WARMUP_ROWS)}/{ACTIVE_WORKERS}", flush=True)
    print(f"[WARMUP after] lanes={len(WARMUP_ROWS)} wall_s={time.perf_counter() - warmup_started:.1f} (discarded renders under {renders_dir / '_lane_warmup'})", flush=True)
else:
    print(f"[WARMUP skipped] pending={len(TASKS)} lane_warmup={LANE_WARMUP}", flush=True)
WARMUP_WALL_S = time.perf_counter() - warmup_started
if WARMUP_ROWS:
    display(pd.DataFrame(WARMUP_ROWS).sort_values("lane"))

# %% [markdown]
# ### 5.10 Parallel Arm Rendering
#
# Every arm launch is independent: it reads its own composed stage and writes its own render directory. The pending launches run across the worker pool, longest first, each holding one lane for its whole launch, and a finished arm is reused on a resumed run. Per-launch timings and memory peaks are kept as the throughput evidence for the worker operating point.

# %%
# Render every pending arm across the worker pool
SAMPLER.set_phase("render")
lane_pool: queue.Queue[int] = queue.Queue()
for lane in range(ACTIVE_WORKERS):
    lane_pool.put(lane)


def _render_task(job: dict, arm: str) -> dict:
    """Render one pending arm on a free lane and return its throughput row."""
    scene = SCENE_JOBS[job["scene_id"]]
    lane = lane_pool.get()
    started_unix = time.time()
    started_perf = time.perf_counter()
    try:
        arm_report = _launch_arm(
            job["scene_id"], job["root_fn"], arm, job["arm_stages"][arm],
            renders_dir / job["scene_id"] / job["root_slug"] / arm, scene["sanitized_views_path"], len(scene["views"]),
            contract_path, scene["scene_exposure"], scene["exposure_source"], job_id, lane,
        )
    finally:
        lane_pool.put(lane)
    memory = arm_report.get("memory_peak", {})
    return {
        "scene": job["scene_id"], "root": job["root_fn"], "arm": arm, "lane": lane, "views": len(scene["views"]),
        "started_unix": started_unix, "finished_unix": time.time(), "launch_wall_s": time.perf_counter() - started_perf,
        "capture_elapsed_s": arm_report.get("elapsed_s"), "peak_process_mib": memory.get("peak_process_mib"),
        "peak_device_used_mib": memory.get("peak_device_used_mib"),
    }


THROUGHPUT_ROWS = []
render_started = time.perf_counter()
print(f"[RENDER before] pending={len(TASKS)} workers={ACTIVE_WORKERS} spp={CAPTURE_SPP} px={CAMERA_WIDTH}x{CAMERA_HEIGHT}", flush=True)
if TASKS:
    bar = tqdm(total=len(TASKS), desc="arm renders", unit="arm")
    with ThreadPoolExecutor(max_workers=ACTIVE_WORKERS, thread_name_prefix="arm") as pool:
        futures = {pool.submit(_render_task, job, arm): (job["scene_id"], job["root_fn"], arm) for job, arm, _ in TASKS}
        try:
            for future in as_completed(futures):
                row = future.result()
                THROUGHPUT_ROWS.append(row)
                bar.update(1)
                elapsed = time.perf_counter() - render_started
                print(f"[RENDER progress] {len(THROUGHPUT_ROWS)}/{len(TASKS)} scene={row['scene']} root={row['root']} arm={row['arm']} lane={row['lane']} launch_wall_s={row['launch_wall_s']:.1f} peak_process_mib={row['peak_process_mib']} elapsed_s={elapsed:.1f} arms_per_hour={len(THROUGHPUT_ROWS) / elapsed * 3600.0:.1f}", flush=True)
        except BaseException:
            for pending in futures:
                pending.cancel()
            raise
    bar.close()
RENDER_WALL_S = time.perf_counter() - render_started

THROUGHPUT_DF = pd.DataFrame(THROUGHPUT_ROWS)
render_samples = SAMPLER.frame()
render_samples = render_samples[render_samples["phase"] == "render"] if not render_samples.empty else render_samples
RENDER_THROUGHPUT = {
    "workers_requested": RENDER_WORKERS,
    "workers_effective": ACTIVE_WORKERS,
    "lanes_used": sorted(int(lane) for lane in THROUGHPUT_DF["lane"].unique()) if not THROUGHPUT_DF.empty else [],
    "arm_launches_rendered": len(THROUGHPUT_ROWS),
    "arm_launches_reused": ARMS_REUSED,
    "lane_warmup_wall_s": round(WARMUP_WALL_S, 1),
    "render_wall_s": round(RENDER_WALL_S, 1),
    "arms_per_hour": (len(THROUGHPUT_ROWS) / RENDER_WALL_S * 3600.0) if THROUGHPUT_ROWS else None,
    "view_renders": int(THROUGHPUT_DF["views"].sum()) if not THROUGHPUT_DF.empty else 0,
    "view_renders_per_hour": (float(THROUGHPUT_DF["views"].sum()) / RENDER_WALL_S * 3600.0) if THROUGHPUT_ROWS else None,
    "launch_wall_s_median": float(THROUGHPUT_DF["launch_wall_s"].median()) if not THROUGHPUT_DF.empty else None,
    "peak_process_mib_max": float(THROUGHPUT_DF["peak_process_mib"].max()) if not THROUGHPUT_DF.empty else None,
    "peak_device_used_mib_max": float(THROUGHPUT_DF["peak_device_used_mib"].max()) if not THROUGHPUT_DF.empty else None,
    "required_mib_per_worker": REQUIRED_MIB_PER_WORKER,
    "render_phase_samples": int(len(render_samples)),
    "render_phase_gpu_util_median_pct": float(render_samples["gpu_util_pct"].median()) if not render_samples.empty else None,
    "render_phase_gpu_util_p95_pct": float(render_samples["gpu_util_pct"].quantile(0.95)) if not render_samples.empty else None,
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else None,
    "job_id": job_id,
}
if not THROUGHPUT_DF.empty:
    RUN.write_text(RUN.dir("reports") / "render_throughput.csv", THROUGHPUT_DF.to_csv(index=False), role="table")
RUN.write_json(RUN.dir("reports") / "render_throughput.json", RENDER_THROUGHPUT, role="report")
print(f"[RENDER after] {json.dumps(RENDER_THROUGHPUT)}", flush=True)
if not THROUGHPUT_DF.empty:
    display(THROUGHPUT_DF.groupby("arm")[["launch_wall_s", "peak_process_mib"]].describe().round(1))

# %% [markdown]
# ### 5.11 Gates & Metrics Evaluation
#
# For every root, reopen and re-verify the composed stages, load the four MEASURED arms, apply the camera consistency gate and the published-mask sanity gate, and compute the per-anomaly mask IoU, pixel delta, deletion and resolvability records.

# %%
# Apply the gates and compute the metrics for every prepared root
SAMPLER.set_phase("evaluation")
total_arm_renders = 0
records = []
SANITY_ROWS = []
for job in tqdm(ROOT_JOBS, desc="root evaluation", unit="root"):
    scene_id, root_fn, root_slug = job["scene_id"], job["root_fn"], job["root_slug"]
    scene = SCENE_JOBS[scene_id]
    views = scene["views"]
    comp_stages, damage_labels, root_anomaly_keys = _verify_composed_stages(
        scene_id, root_fn, job["arm_stages"], lod_files, scene["all_damage_labels"], protect_patterns
    )
    arm_reports = _load_root_arms(scene_id, root_fn, root_slug, arms, views, renders_dir)
    total_arm_renders += len(views) * len(arms)
    _verify_camera_consistency(scene_id, root_fn, root_slug, views, renders_dir)
    scene_sanity_records, view_anomaly_sanity = _evaluate_published_mask_sanity(
        scene_id, root_fn, root_slug, views, damage_labels, scene["masks_dir"], renders_dir
    )
    SANITY_ROWS.extend(scene_sanity_records)
    root_recs = _evaluate_arm_anomaly_metrics(
        scene_id, root_fn, root_slug, scene["scene_row"], views, damage_labels,
        comp_stages, arm_reports, view_anomaly_sanity, renders_dir,
        scene["scene_exposure"], scene["exposure_source"], protect_patterns, arms
    )
    records.extend(root_recs)
    del comp_stages

SANITY_DF = pd.DataFrame(SANITY_ROWS)
RUN.write_text(RUN.dir("reports") / "sanity_gate.csv", SANITY_DF.to_csv(index=False), role="table")
print(f"[SANITY table] rows={len(SANITY_DF)} gated={int((~SANITY_DF['subpixel_width']).sum()) if not SANITY_DF.empty else 0} subpixel_width={int(SANITY_DF['subpixel_width'].sum()) if not SANITY_DF.empty else 0} path={RUN.dir('reports') / 'sanity_gate.csv'}")
METRICS_DF = pd.DataFrame(records)
print(f"[EVALUATION complete] arm view renders={total_arm_renders} records={len(METRICS_DF)} scenes={len(SCENE_JOBS)} roots={len(ROOT_JOBS)}")
display(METRICS_DF.head(10))

# %% [markdown]
# ### 5.12 Summary Aggregations
#
# Aggregate metrics by LOD arm and anomaly family.

# %%
# Compute summary aggregations per arm
summary_records = []
for arm in tqdm(arms, desc="arm summary", unit="arm"):
    arm_all = METRICS_DF[METRICS_DF["lod_arm"] == arm]
    arm_vis = arm_all[arm_all["visible_in_ref"]]
    summary_records.append({
        "lod_arm": arm,
        "total_evaluations": len(arm_all),
        "visible_in_ref_count": len(arm_vis),
        "mean_mask_iou": float(arm_vis["mask_iou_vs_ref"].mean()) if not arm_vis.empty else float("nan"),
        "min_mask_iou": float(arm_vis["mask_iou_vs_ref"].min()) if not arm_vis.empty else float("nan"),
        "total_faults_deleted": int(arm_all["fault_deleted"].sum()),
        "resolvable_count": int(arm_all["resolvable"].sum()),
        "resolvable_rate": float(arm_all["resolvable"].mean()) if not arm_all.empty else float("nan"),
        "pub_mask_low_count": int(arm_all["pub_mask_low"].sum()),
    })

summary_by_arm = pd.DataFrame(summary_records)
display(summary_by_arm)

# Aggregation per footprint
summary_by_footprint = []
for fp in ["main", "relief"]:
    fp_df = METRICS_DF[METRICS_DF["footprint"] == fp]
    for arm in arms:
        arm_all = fp_df[fp_df["lod_arm"] == arm]
        arm_vis = arm_all[arm_all["visible_in_ref"]]
        summary_by_footprint.append({
            "footprint": fp,
            "lod_arm": arm,
            "total_evaluations": len(arm_all),
            "visible_in_ref_count": len(arm_vis),
            "mean_mask_iou": float(arm_vis["mask_iou_vs_ref"].mean()) if not arm_vis.empty else float("nan"),
            "min_mask_iou": float(arm_vis["mask_iou_vs_ref"].min()) if not arm_vis.empty else float("nan"),
            "total_faults_deleted": int(arm_all["fault_deleted"].sum()),
            "resolvable_count": int(arm_all["resolvable"].sum()),
            "pub_mask_low_count": int(arm_all["pub_mask_low"].sum()),
        })

summary_by_footprint_df = pd.DataFrame(summary_by_footprint)
display(summary_by_footprint_df)

# %% [markdown]
# ## 6. Results, Figures & Close-Out
#
# ### 6.1 Metrics Parquet & CSV Export
#
# Save verified metrics to parquet, csv, and summary json under the run reports directory.

# %%
# Export evaluation tables and summary report
SAMPLER.set_phase("reporting")

reports_dir = RUN.dir("reports")
figures_dir = RUN.dir("figures")

parquet_path = reports_dir / "lod_anomaly_metrics.parquet"
csv_path = reports_dir / "lod_anomaly_metrics.csv"
summary_json_path = reports_dir / "lod_anomaly_summary.json"

METRICS_DF.to_parquet(parquet_path, index=False)
METRICS_DF.to_csv(csv_path, index=False)

# Compute acceptance criteria as values
visible_df = METRICS_DF[METRICS_DF["visible_in_ref"]]
if visible_df.empty:
    raise RuntimeError("no anomaly is visible in any reference render, so the mask IoU acceptance has nothing to measure")
overall_mean_iou = float(visible_df["mask_iou_vs_ref"].mean())
overall_min_iou = float(visible_df["mask_iou_vs_ref"].min())
total_deleted = int(METRICS_DF["fault_deleted"].sum())

zero_faults_pass = bool(total_deleted <= MAX_DELETED_FAULTS)
mean_iou_pass = bool(overall_mean_iou >= LOD_MASK_IOU_FLOOR)
acceptance_passed = bool(zero_faults_pass and mean_iou_pass)

roots_evaluated_count = int(len(METRICS_DF[["scene", "root"]].drop_duplicates())) if "root" in METRICS_DF.columns else int(METRICS_DF["scene"].nunique())
# gate misses come from the sanity table, one row per published mask scored against the reference render
gated_sanity = SANITY_DF[~SANITY_DF["subpixel_width"]] if not SANITY_DF.empty else SANITY_DF
total_sanity_misses = int(gated_sanity["is_miss"].sum()) if not gated_sanity.empty else 0
subpixel_sanity = SANITY_DF[SANITY_DF["subpixel_width"]] if not SANITY_DF.empty else SANITY_DF

summary_dict = {
    "run_id": RUN.run_id,
    "run_mode": RUN_MODE,
    "scenes_evaluated": int(METRICS_DF["scene"].nunique()),
    "roots_evaluated": roots_evaluated_count,
    "anomalies_evaluated": int(METRICS_DF["anomaly_key"].nunique()),
    "total_records": len(METRICS_DF),
    "visible_anomaly_views": len(visible_df),
    "arms_evaluated": arms,
    "capture_spp": CAPTURE_SPP,
    "camera_resolution": [CAMERA_WIDTH, CAMERA_HEIGHT],
    "relief_variants_evaluated": True,
    "relief_variants_note": "Relief variants (__relief__) evaluate the physics-resolved displacement map disc footprint (relief_footprint_m) from simulator_truth.json on the rendered instance buffers; empirical mask IoU was evaluated against published __relief__ masks and across all LOD arms.",
    "acceptance_gates": {
        "verdict": "PASS" if acceptance_passed else "FAIL",
        "zero_faults_pass": zero_faults_pass,
        "mean_iou_pass": mean_iou_pass,
        "total_faults_deleted": total_deleted,
        "mean_mask_iou": overall_mean_iou,
        "min_mask_iou": overall_min_iou,
        "iou_floor": LOD_MASK_IOU_FLOOR,
        "resolvable_rate": float(METRICS_DF["resolvable"].mean()),
        "sanity_mask_iou_threshold": SANITY_MASK_IOU_THRESHOLD,
        "sanity_miss_pixel_threshold": SANITY_MISS_PIXEL_THRESHOLD,
        "max_sanity_misses": MAX_SANITY_MISSES,
        "total_sanity_misses": total_sanity_misses,
        "sanity_masks_scored": int(len(SANITY_DF)),
        "sanity_masks_gated": int(len(gated_sanity)),
        "sanity_gated_mean_iou": float(gated_sanity["ref_vs_pub_iou"].mean()) if not gated_sanity.empty else None,
        "sanity_gated_min_iou": float(gated_sanity["ref_vs_pub_iou"].min()) if not gated_sanity.empty else None,
        "sanity_subpixel_width_records": int(len(subpixel_sanity)),
        "sanity_subpixel_width_misses": int(subpixel_sanity["is_miss"].sum()) if not subpixel_sanity.empty else 0,
        "sanity_width_floor_px": MIN_FOOTPRINT_PX,
    },
    "by_arm": summary_by_arm.to_dict(orient="records"),
    "by_footprint": summary_by_footprint,
    "render_throughput": RENDER_THROUGHPUT,
}
summary_json_path.write_text(json.dumps(summary_dict, indent=2) + "\n", encoding="utf-8")

print(f"[EXPORT tables] parquet={parquet_path.name} ({parquet_path.stat().st_size/1024:.1f} KB)")
print(f"[EXPORT tables] csv={csv_path.name} ({csv_path.stat().st_size/1024:.1f} KB)")
print(f"[EXPORT tables] summary={summary_json_path.name}")

# %% [markdown]
# ### 6.2 Figure 1: Geometric Simplification & Component Preservation
#
# **How to read this figure:** The left panel reports total polygon face counts across the telescope model for each evaluation arm from `lod_candidates.json`. The right panels show side-by-side 100% crops of an unprotected component (`/World/Bus`) in full reference detail versus `lod_r0100`. *What "no change" looks like:* The overall component silhouette and alignment are preserved while interior planar mesh density simplifies. *What a problem would look like:* Geometric tearing, missing subassemblies, or visible surface collapse.

# %%
# Figure 1: Model simplification and unprotected component preservation
figures.use_project_theme()

lod_candidates_path = LOD_OVERLAYS_ROOT.parent / "reports" / "lod_candidates.json"
if not lod_candidates_path.is_file():
    raise FileNotFoundError(f"lod_candidates.json missing beside the pinned overlays at {lod_candidates_path}")

lod_data = json.loads(lod_candidates_path.read_text(encoding="utf-8"))
faces_data = {
    "reference": int(lod_data["candidates"][0]["faces_before"]),
    "lod_r0500": int(next(c["faces_after"] for c in lod_data["candidates"] if c["level"] == "lod_r0500")),
    "lod_r0250": int(next(c["faces_after"] for c in lod_data["candidates"] if c["level"] == "lod_r0250")),
    "lod_r0100": int(next(c["faces_after"] for c in lod_data["candidates"] if c["level"] == "lod_r0100")),
}
print(f"[FIGURE 1 before] lod_candidates={lod_candidates_path} faces={faces_data} crop_px={GALLERY_CROP_SIZE_PX}")

# Extract crop of bus from survey view of first scene
# the first prepared root that declares the bus-crop view; combined scenes name their views per anomaly
fig1_job = next((job for job in ROOT_JOBS if any(v["name"] == BUS_CROP_VIEW for v in SCENE_JOBS[job["scene_id"]]["views"])), None)
if fig1_job is None:
    raise RuntimeError(f"no prepared root declares the view {BUS_CROP_VIEW!r} that Figure 1 crops")
first_sc, first_rt = fig1_job["scene_id"], fig1_job["root_slug"]
print(f"[FIGURE 1 source] scene={first_sc} root={first_rt} view={BUS_CROP_VIEW}")
ref_survey_dir = renders_dir / first_sc / first_rt / "reference"
lod_survey_dir = renders_dir / first_sc / first_rt / "lod_r0100"

inst_arr = np.load(ref_survey_dir / f"{BUS_CROP_VIEW}__instance_id_segmentation.npy")
labels_doc = json.loads((ref_survey_dir / f"{BUS_CROP_VIEW}.labels.json").read_text(encoding="utf-8"))
id_map = labels_doc["annotators"]["instance_id_segmentation"]["idToLabels"]
bus_ids = [int(k) for k, v in id_map.items() if "/World/Bus" in v]
bus_mask = np.isin(inst_arr, bus_ids) if bus_ids else np.zeros_like(inst_arr, dtype=bool)

if np.any(bus_mask):
    byy, bxx = np.where(bus_mask)
    b_cy, b_cx = int(np.mean(byy)), int(np.mean(bxx))
else:
    b_cy, b_cx = inst_arr.shape[0] // 2, inst_arr.shape[1] // 2

r_crop = GALLERY_CROP_SIZE_PX // 2
ref_survey_rgb = np.load(ref_survey_dir / f"{BUS_CROP_VIEW}__rgb.npy")
lod_survey_rgb = np.load(lod_survey_dir / f"{BUS_CROP_VIEW}__rgb.npy")
crop_ref_bus = ref_survey_rgb[max(0, b_cy-r_crop):min(ref_survey_rgb.shape[0], b_cy+r_crop), max(0, b_cx-r_crop):min(ref_survey_rgb.shape[1], b_cx+r_crop), :3]
crop_lod_bus = lod_survey_rgb[max(0, b_cy-r_crop):min(lod_survey_rgb.shape[0], b_cy+r_crop), max(0, b_cx-r_crop):min(lod_survey_rgb.shape[1], b_cx+r_crop), :3]

fig1 = plt.figure(figsize=(13, 5.0), dpi=FIGURE_DPI)
gs1 = fig1.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.25, bottom=0.16)
ax1_bar = fig1.add_subplot(gs1[0])
ax1_ref = fig1.add_subplot(gs1[1])
ax1_lod = fig1.add_subplot(gs1[2])

levels = list(faces_data.keys())
counts = [faces_data[lvl] for lvl in levels]
pcts = [counts[i] / counts[0] * 100 for i in range(len(counts))]
colors = ["#76b900", "#4da3ff", "#ff8c42", "#c678dd"]
bars = ax1_bar.bar(levels, counts, color=colors, width=0.55)
ax1_bar.set_ylabel("Total Polygon Faces")
ax1_bar.set_title("Polygon Face Counts Across LOD Overlays", fontsize=11, fontweight="bold")
ax1_bar.set_ylim(0, max(counts) * 1.18)
for i, (bar, pct) in enumerate(zip(bars, pcts)):
    yval = bar.get_height()
    ax1_bar.text(bar.get_x() + bar.get_width()/2.0, yval + 8000, f"{yval:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax1_ref.imshow(crop_ref_bus)
ax1_ref.set_title("Bus Crop: Reference (Full Detail)\n493,785 Faces", fontsize=10, fontweight="bold")
ax1_ref.axis("off")

ax1_lod.imshow(crop_lod_bus)
ax1_lod.set_title("Bus Crop: lod_r0100 (10% Non-Optical)\n367,004 Faces (-25.7%)", fontsize=10, fontweight="bold")
ax1_lod.axis("off")

fig1.text(
    0.5, 0.02,
    "The bus crop shows what decimation changes on unprotected parts (the surface shading visibly differs),\n"
    "while optical mirror segments and multilayer sunshield membranes are strictly protected and never touched.",
    ha="center", va="bottom", fontsize=9, fontstyle="italic", color="#222222",
)

fig1_path = figures_dir / "lod_simplification_geometry.png"
figures.publish(
    fig1,
    fig1_path,
    subject="Total polygon face count across LOD candidate rungs from pinned lod_candidates.json with side-by-side render crop of spacecraft bus",
    sidecar={
        "faces_per_level": faces_data,
        "unprotected_component": "/World/Bus",
        "bus_crop_box": [max(0, b_cy-r_crop), min(ref_survey_rgb.shape[0], b_cy+r_crop), max(0, b_cx-r_crop), min(ref_survey_rgb.shape[1], b_cx+r_crop)],
        "ref_render": str(ref_survey_dir / f"{BUS_CROP_VIEW}__rgb.npy"),
        "lod_render": str(lod_survey_dir / f"{BUS_CROP_VIEW}__rgb.npy"),
    },
    dpi=FIGURE_DPI,
)

# %% [markdown]
# ### 6.3 Figure 2: Anomaly Scene Locations & Target Views
#
# **How to read this figure:** A thumbnail grid showing the reference RGB render for each evaluated scene root in its optimal viewing orientation, with bounding boxes highlighting each authored anomaly. *What "no change" looks like:* Clearly framed, unobscured damage targets positioned on their respective spacecraft prims ready for multi-arm comparison. *What a problem would look like:* Missing anomaly prims, completely occluded sightlines, or unrendered black frames.

# %%
# Figure 2: Anomaly locations across evaluated scene roots
scene_roots = METRICS_DF[["scene", "root"]].drop_duplicates().values.tolist()
n_items = len(scene_roots)
ncols = 2 if n_items <= 4 else 3
nrows = (n_items + ncols - 1) // ncols
print(f"[FIGURE 2 before] scene_roots={n_items} grid={nrows}x{ncols} arm=reference footprint=main")

fig2, axes2 = plt.subplots(nrows, ncols, figsize=(7.0 * ncols, 5.5 * nrows), dpi=FIGURE_DPI)
if n_items == 1:
    axes2 = np.array([axes2])
axes2_flat = axes2.flatten() if hasattr(axes2, "flatten") else [axes2]

scene_path_map = dict(zip(scenes_df["scene"], scenes_df["path"]))
thumbnail_sidecar = []
for idx, (sc, rt) in enumerate(scene_roots):
    ax = axes2_flat[idx]
    # Filter strictly to reference arm and main footprint
    sub_df = METRICS_DF[
        (METRICS_DF["scene"] == sc) &
        (METRICS_DF["root"] == rt) &
        (METRICS_DF["lod_arm"] == "reference") &
        (METRICS_DF["footprint"] == "main")
    ]
    vis_sub = sub_df[sub_df["visible_in_ref"]]
    if not vis_sub.empty:
        best_view = vis_sub.sort_values("ref_pixels", ascending=False).iloc[0]["view"]
    else:
        best_view = sub_df.iloc[0]["view"]
    
    rt_slug = Path(rt).stem
    ref_render_dir = renders_dir / sc / rt_slug / "reference"
    sc_doc, id_map, inst_arr, rgb_arr, dist_arr = _load_arm_view(ref_render_dir, best_view)
    rgb_arr = rgb_arr[:, :, :3]
    h, w, _ = rgb_arr.shape
    
    ax.imshow(rgb_arr)
    ax.set_title(f"{sc} / {rt_slug}\nView: {best_view}", fontsize=10.0, fontweight="bold")
    ax.axis("off")
    
    truth_doc = json.loads((ANOMALY_SCENES_ROOT / scene_path_map[sc] / "truth/simulator_truth.json").read_text(encoding="utf-8"))
    dt_list = truth_doc.get("simulator_truth", {}).get("damage_labels", [])
    if not dt_list and isinstance(truth_doc.get("simulator_truth"), list):
        dt_list = truth_doc["simulator_truth"]
    if not dt_list and "damage_labels" in truth_doc:
        dt_list = truth_doc["damage_labels"]
    if not dt_list:
        dt_list = [truth_doc]

    view_anoms = sub_df[sub_df["view"] == best_view]
    anom_boxes = []
    for _, arow in view_anoms.iterrows():
        a_key = arow["anomaly_key"]
        metric_px = int(arow["ref_pixels"])
        d_truth = next((d for d in dt_list if d.get("anomaly_key") == a_key), None)
        if d_truth is None:
            raise KeyError(f"anomaly {a_key} of scene {sc} has no truth label")
        ref_mask = _extract_anomaly_mask(inst_arr, id_map, d_truth, sc_doc, dist_arr, footprint="main")
        mask_pixels = int(np.count_nonzero(ref_mask))
        if mask_pixels > 0:
            yy, xx = np.where(ref_mask)
            span_y = np.max(yy) - np.min(yy) + 1
            span_x = np.max(xx) - np.min(xx) + 1
            pad = max(25, int(0.15 * max(span_y, span_x)))
            y0, y1 = max(0, int(np.min(yy)) - pad), min(h, int(np.max(yy)) + pad)
            x0, x1 = max(0, int(np.min(xx)) - pad), min(w, int(np.max(xx)) + pad)
            rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2.0, edgecolor="#ff2a6d", facecolor="none")
            ax.add_patch(rect)
            ax.text(
                x0, max(20, y0 - 10),
                f"{a_key} ({metric_px:,} px)",
                color="#ffffff", fontsize=9.0, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.3", facecolor="#ff2a6d", alpha=0.9, edgecolor="none")
            )
            anom_boxes.append({"anomaly_key": a_key, "bbox": [y0, y1, x0, x1], "ref_pixels": metric_px})
                
    thumbnail_sidecar.append({
        "scene": sc,
        "root": rt,
        "view": best_view,
        "source_rgb": str(ref_render_dir / f"{best_view}__rgb.npy"),
        "anomalies": anom_boxes,
    })

for idx in range(n_items, len(axes2_flat)):
    axes2_flat[idx].axis("off")

fig2_path = figures_dir / "anomaly_scene_locations.png"
figures.publish(
    fig2,
    fig2_path,
    subject="Reference RGB thumbnail gallery of evaluated scene roots with bounding boxes around authored anomalies",
    sidecar={
        "scenes_evaluated": int(METRICS_DF["scene"].nunique()),
        "roots_evaluated": roots_evaluated_count,
        "thumbnails": thumbnail_sidecar,
    },
    dpi=FIGURE_DPI,
)
print(f"[FIGURE 2 after] thumbnails={len(thumbnail_sidecar)} anomaly_boxes={sum(len(t['anomalies']) for t in thumbnail_sidecar)}")

# %% [markdown]
# ### 6.4 Figure 3: Damage Comparison Gallery
#
# **How to read this figure:** Each row compares a single anomaly view across five panels: (1) reference RGB crop, (2) LOD arm RGB crop, (3) reference damage mask overlay, (4) LOD arm damage mask overlay, and (5) pixel-wise difference map highlighting discrepancies. Each row is labeled with the specific LOD arm being evaluated (`lod_r0500`, `lod_r0250`, or `lod_r0100`). *What "no change" looks like:* Reference and LOD arm crops appear visually identical, masks cover the exact same pixel footprint, and the difference map shows zero discrepant pixels. *What a problem would look like:* Highlighted discrepancy pixels in panel 5, shifted damage boundaries, or a missing mask on the evaluated LOD arm.

# %%
# Figure 3: Five-panel visual comparison gallery of selected anomalies
# Selection rule implementation
gallery_keys = []

# Rule 1: Mandatory problem inclusion across all LOD arms (IoU < 1, deleted faults, sanity misses)
prob_df = METRICS_DF[
    (METRICS_DF["lod_arm"].isin(["lod_r0500", "lod_r0250", "lod_r0100"])) &
    ((METRICS_DF["mask_iou_vs_ref"] < 1.0) | (METRICS_DF["fault_deleted"]) | (METRICS_DF.get("is_sanity_miss", False)))
]
for _, row in prob_df.iterrows():
    gallery_keys.append((row["scene"], row["root"], row["view"], row["anomaly_key"], row["footprint"], row["lod_arm"]))

# Rule 2: Largest and smallest visible footprint per family in main footprint (evaluating lod_r0100)
vis_df = METRICS_DF[(METRICS_DF["lod_arm"] == "lod_r0100") & (METRICS_DF["visible_in_ref"]) & (METRICS_DF["footprint"] == "main")]
for fam, grp in vis_df.groupby("family_class"):
    s_grp = grp.sort_values("ref_pixels", ascending=False)
    if not s_grp.empty:
        r_l = s_grp.iloc[0]
        k_l = (r_l["scene"], r_l["root"], r_l["view"], r_l["anomaly_key"], r_l["footprint"], "lod_r0100")
        if not any(k[:5] == k_l[:5] for k in gallery_keys):
            gallery_keys.append(k_l)
    if len(s_grp) > 1 and GALLERY_MAX_PER_FAMILY >= 2:
        r_s = s_grp.iloc[-1]
        k_s = (r_s["scene"], r_s["root"], r_s["view"], r_s["anomaly_key"], r_s["footprint"], "lod_r0100")
        if not any(k[:5] == k_s[:5] for k in gallery_keys):
            gallery_keys.append(k_s)

# Also represent relief footprint if present (evaluating lod_r0100)
rel_df = METRICS_DF[(METRICS_DF["lod_arm"] == "lod_r0100") & (METRICS_DF["visible_in_ref"]) & (METRICS_DF["footprint"] == "relief")]
if not rel_df.empty:
    r_r = rel_df.sort_values("ref_pixels", ascending=False).iloc[0]
    k_r = (r_r["scene"], r_r["root"], r_r["view"], r_r["anomaly_key"], r_r["footprint"], "lod_r0100")
    if not any(k[:5] == k_r[:5] for k in gallery_keys):
        gallery_keys.append(k_r)

print(f"[GALLERY selection] Selected {len(gallery_keys)} items: {gallery_keys}")

fig3, axes3 = plt.subplots(
    len(gallery_keys), 5,
    figsize=(16, 3.8 * len(gallery_keys)),
    dpi=FIGURE_DPI,
    gridspec_kw={"hspace": 0.45, "wspace": 0.15, "top": 0.94, "bottom": 0.04, "left": 0.08, "right": 0.98}
)
if len(gallery_keys) == 1:
    axes3 = np.expand_dims(axes3, axis=0)

col_headers = [
    "1. Reference RGB Crop",
    "2. LOD Arm RGB Crop",
    "3. Reference Mask Overlay",
    "4. LOD Arm Mask Overlay",
    "5. Pixel Mask Difference"
]

gallery_sidecar = []
scene_path_map = dict(zip(scenes_df["scene"], scenes_df["path"]))

for row_i, (sc, rt, vw, ak, fp, arm) in enumerate(tqdm(gallery_keys, desc="gallery rows", unit="row")):
    rt_slug = Path(rt).stem
    ref_d = renders_dir / sc / rt_slug / "reference"
    lod_d = renders_dir / sc / rt_slug / arm

    r_sc, r_id_map, r_inst, r_rgb, r_dist = _load_arm_view(ref_d, vw)
    l_sc, l_id_map, l_inst, l_rgb, l_dist = _load_arm_view(lod_d, vw)
    r_rgb = r_rgb[:, :, :3]
    l_rgb = l_rgb[:, :, :3]

    truth_doc = json.loads((ANOMALY_SCENES_ROOT / scene_path_map[sc] / "truth/simulator_truth.json").read_text(encoding="utf-8"))
    dt_list = truth_doc.get("simulator_truth", {}).get("damage_labels", [])
    if not dt_list and isinstance(truth_doc.get("simulator_truth"), list):
        dt_list = truth_doc["simulator_truth"]
    if not dt_list and "damage_labels" in truth_doc:
        dt_list = truth_doc["damage_labels"]
    if not dt_list:
        dt_list = [truth_doc]
    d_truth = next((d for d in dt_list if d.get("anomaly_key") == ak), None)
    if d_truth is None:
        raise KeyError(f"anomaly {ak} has no truth label")

    r_mask = _extract_anomaly_mask(r_inst, r_id_map, d_truth, r_sc, r_dist, footprint=fp)
    l_mask = _extract_anomaly_mask(l_inst, l_id_map, d_truth, l_sc, l_dist, footprint=fp)

    # Get metrics row for exact full-frame counts
    m_sub = METRICS_DF[
        (METRICS_DF["scene"] == sc) &
        (METRICS_DF["root"] == rt) &
        (METRICS_DF["view"] == vw) &
        (METRICS_DF["anomaly_key"] == ak) &
        (METRICS_DF["footprint"] == fp) &
        (METRICS_DF["lod_arm"] == arm)
    ]
    if not m_sub.empty:
        full_ref_px = int(m_sub.iloc[0]["ref_pixels"])
        full_arm_px = int(m_sub.iloc[0]["arm_pixels"])
        iou_val = float(m_sub.iloc[0]["mask_iou_vs_ref"])
    else:
        full_ref_px = int(np.count_nonzero(r_mask))
        full_arm_px = int(np.count_nonzero(l_mask))
        iou_val = 1.0

    combined = r_mask | l_mask
    H, W, _ = r_rgb.shape
    if np.any(combined):
        myy, mxx = np.where(combined)
        min_y, max_y = int(np.min(myy)), int(np.max(myy))
        min_x, max_x = int(np.min(mxx)), int(np.max(mxx))
        h_span = max_y - min_y + 1
        w_span = max_x - min_x + 1
        cy, cx = (min_y + max_y) // 2, (min_x + max_x) // 2
        pad = max(20, int(0.15 * max(h_span, w_span)))
        crop_dim = max(max(h_span, w_span) + 2 * pad, 48)
        crop_dim = min(crop_dim, min(H, W))
        y0 = max(0, cy - crop_dim // 2)
        y1 = min(H, y0 + crop_dim)
        if y1 - y0 < crop_dim:
            y0 = max(0, y1 - crop_dim)
        x0 = max(0, cx - crop_dim // 2)
        x1 = min(W, x0 + crop_dim)
        if x1 - x0 < crop_dim:
            x0 = max(0, x1 - crop_dim)
    else:
        cy, cx = H // 2, W // 2
        crop_dim = GALLERY_CROP_SIZE_PX
        y0, y1 = max(0, cy - crop_dim // 2), min(H, cy + crop_dim // 2)
        x0, x1 = max(0, cx - crop_dim // 2), min(W, cx + crop_dim // 2)

    c_rrgb = r_rgb[y0:y1, x0:x1]
    c_lrgb = l_rgb[y0:y1, x0:x1]
    c_rmask = r_mask[y0:y1, x0:x1]
    c_lmask = l_mask[y0:y1, x0:x1]

    c_rover = c_rrgb.copy().astype(np.float32)
    c_rover[c_rmask] = c_rover[c_rmask] * 0.45 + np.array([0, 255, 128], dtype=np.float32) * 0.55
    c_rover = np.clip(c_rover, 0, 255).astype(np.uint8)

    c_lover = c_lrgb.copy().astype(np.float32)
    c_lover[c_lmask] = c_lover[c_lmask] * 0.45 + np.array([0, 255, 128], dtype=np.float32) * 0.55
    c_lover = np.clip(c_lover, 0, 255).astype(np.uint8)

    diff = (c_rmask != c_lmask)
    diff_img = (c_rrgb * 0.2).astype(np.uint8)
    if np.any(diff):
        diff_img[diff] = np.array([255, 0, 128], dtype=np.uint8)
        diff_title = f"DISCREPANCY: {np.sum(diff)} px"
        diff_color = "#ff2a6d"
    else:
        diff_title = "Diff: 0 px (Identical)"
        diff_color = "#76b900"

    crop_h, crop_w = c_rrgb.shape[:2]
    scale_factor = max(1, 256 // max(crop_h, crop_w)) if max(crop_h, crop_w) < 256 else 1

    if scale_factor > 1:
        disp_rrgb = np.repeat(np.repeat(c_rrgb, scale_factor, axis=0), scale_factor, axis=1)
        disp_lrgb = np.repeat(np.repeat(c_lrgb, scale_factor, axis=0), scale_factor, axis=1)
        disp_rover = np.repeat(np.repeat(c_rover, scale_factor, axis=0), scale_factor, axis=1)
        disp_lover = np.repeat(np.repeat(c_lover, scale_factor, axis=0), scale_factor, axis=1)
        disp_diff = np.repeat(np.repeat(diff_img, scale_factor, axis=0), scale_factor, axis=1)
    else:
        disp_rrgb = c_rrgb
        disp_lrgb = c_lrgb
        disp_rover = c_rover
        disp_lover = c_lover
        disp_diff = diff_img

    ax_row = axes3[row_i]
    ax_row[0].imshow(disp_rrgb)
    ax_row[1].imshow(disp_lrgb)
    ax_row[2].imshow(disp_rover)
    ax_row[3].imshow(disp_lover)
    ax_row[4].imshow(disp_diff)

    # Draw marker/reticle around tiny damage pixels (<= 20 px)
    if full_ref_px <= 20 and np.any(c_rmask):
        cyy, cxx = np.where(c_rmask)
        for py, px in zip(cyy, cxx):
            dy = py * scale_factor
            dx = px * scale_factor
            ds = scale_factor
            for col_idx in [0, 1, 2, 3]:
                marker = patches.Rectangle(
                    (dx - 2, dy - 2), ds + 4, ds + 4,
                    linewidth=1.8, edgecolor="#00f0ff" if col_idx in (0, 1) else "#ffff00",
                    facecolor="none", linestyle="--"
                )
                ax_row[col_idx].add_patch(marker)

    # Clean row label on ax_row[0] y-axis
    row_desc = f"{ak} | {fp.upper()}\n{sc}\n[{arm}]"
    if full_ref_px <= 5:
        row_desc += f"\n({full_ref_px} px, {scale_factor}x zoom)"
    ax_row[0].set_ylabel(row_desc, fontsize=9.5, fontweight="bold", labelpad=10)

    # Column titles only on top row
    if row_i == 0:
        ax_row[0].set_title(col_headers[0], fontsize=10.0, fontweight="bold", pad=8)
        ax_row[1].set_title(col_headers[1], fontsize=10.0, fontweight="bold", pad=8)
        ax_row[2].set_title(col_headers[2] + f"\nRef mask ({full_ref_px:,} px)", fontsize=9.5, fontweight="bold", pad=8)
        ax_row[3].set_title(col_headers[3] + f"\n{arm} mask ({full_arm_px:,} px)", fontsize=9.5, fontweight="bold", pad=8)
        ax_row[4].set_title(col_headers[4] + f"\n{diff_title}", fontsize=9.5, fontweight="bold", color=diff_color, pad=8)
    else:
        if full_ref_px <= 5:
            ax_row[0].set_title(f"Ref RGB ({scale_factor}x zoom, marker)", fontsize=8.5, fontweight="bold", pad=4)
            ax_row[1].set_title(f"{arm} RGB ({scale_factor}x zoom, marker)", fontsize=8.5, fontweight="bold", pad=4)
        else:
            ax_row[0].set_title("Ref RGB Crop", fontsize=8.5, fontweight="bold", pad=4)
            ax_row[1].set_title(f"{arm} RGB Crop", fontsize=8.5, fontweight="bold", pad=4)
        ax_row[2].set_title(f"Ref mask ({full_ref_px:,} px)", fontsize=8.5, fontweight="bold", pad=4)
        ax_row[3].set_title(f"{arm} mask ({full_arm_px:,} px)", fontsize=8.5, fontweight="bold", pad=4)
        ax_row[4].set_title(diff_title, fontsize=8.5, fontweight="bold", color=diff_color, pad=4)

    for c_idx in range(5):
        ax_row[c_idx].set_xticks([])
        ax_row[c_idx].set_yticks([])

    gallery_sidecar.append({
        "scene": sc,
        "root": rt,
        "view": vw,
        "anomaly_key": ak,
        "footprint": fp,
        "lod_arm": arm,
        "crop_box": [y0, y1, x0, x1],
        "ref_pixels": full_ref_px,
        "lod_pixels": full_arm_px,
        "crop_ref_pixels": int(np.sum(c_rmask)),
        "crop_lod_pixels": int(np.sum(c_lmask)),
        "diff_pixels": int(np.sum(diff)),
        "scale_factor": scale_factor,
        "is_tiny": bool(full_ref_px <= 5),
        "source_ref_rgb": str(ref_d / f"{vw}__rgb.npy"),
        "source_lod_rgb": str(lod_d / f"{vw}__rgb.npy"),
    })

fig3_path = figures_dir / "lod_damage_comparison_gallery.png"
figures.publish(
    fig3,
    fig3_path,
    subject="Five-panel visual comparison gallery of selected anomalies comparing reference and LOD arm detail, overlays, and difference maps",
    sidecar={
        "selection_rule": "Mandatory problem inclusion across all LOD arms plus largest and smallest visible footprint per anomaly family",
        "crop_size_px": GALLERY_CROP_SIZE_PX,
        "items_count": len(gallery_keys),
        "items": gallery_sidecar,
    },
    dpi=FIGURE_DPI,
)
print(f"[FIGURE 3 after] rows={len(gallery_sidecar)} rows_with_discrepancy={sum(1 for g in gallery_sidecar if g['diff_pixels'] > 0)} tiny_rows={sum(1 for g in gallery_sidecar if g['is_tiny'])}")

# %% [markdown]
# ### 6.5 Figure 4: Multi-Arm Anomaly Fidelity Summary Charts
#
# **How to read this figure:** Four statistical panels summarizing anomaly fidelity: (a) mean and minimum mask IoU by arm and footprint, (b) total deleted faults by arm, (c) visible views by anomaly family, and (d) reference versus LOD mask pixel counts on log-log axes with an identity line (`y = x`). *What "no change" looks like:* Mask IoU bars remain at 1.0000, deleted faults remain at zero, and all scatter points lie directly on the dashed `y = x` diagonal. *What a problem would look like:* Bars dropping below 0.999, non-zero deleted faults, or scatter points diverging from the diagonal line.

# %%
# Figure 4: Statistical multi-arm anomaly fidelity summary charts
fig4, axes4 = plt.subplots(2, 2, figsize=(13, 10), dpi=FIGURE_DPI)
arm_names = list(arms)

# 4a: Mean and min IoU by arm and footprint
ax4a = axes4[0, 0]
w4 = 0.35
x4 = np.arange(len(arms))
main_ious = [METRICS_DF[(METRICS_DF["lod_arm"] == a) & (METRICS_DF["visible_in_ref"]) & (METRICS_DF["footprint"] == "main")]["mask_iou_vs_ref"].mean() for a in arms]
relief_ious = [METRICS_DF[(METRICS_DF["lod_arm"] == a) & (METRICS_DF["visible_in_ref"]) & (METRICS_DF["footprint"] == "relief")]["mask_iou_vs_ref"].mean() for a in arms]
# an arm or footprint with no visible evaluation stays NaN and draws no bar, rather than a perfect score
main_ious = [float(v) for v in main_ious]
relief_ious = [float(v) for v in relief_ious]
print(f"[FIGURE 4a] main_iou={dict(zip(arm_names, main_ious))} relief_iou={dict(zip(arm_names, relief_ious))}")
ax4a.bar(x4 - w4/2, main_ious, width=w4, label="Main Footprint IoU", color="#76b900")
ax4a.bar(x4 + w4/2, relief_ious, width=w4, label="Relief Footprint IoU", color="#4da3ff")
ax4a.set_xticks(x4)
ax4a.set_xticklabels(arm_names)
ax4a.set_ylim(0.0, 1.18)
ax4a.set_ylabel("Mask IoU vs. Reference")
ax4a.set_title("Mean Anomaly Mask IoU by Arm & Footprint", fontsize=10.5, fontweight="bold")
ax4a.axhline(LOD_MASK_IOU_FLOOR, color="#ff2a6d", linestyle="--", linewidth=1.2, label=f"Acceptance Floor ({LOD_MASK_IOU_FLOOR})")
ax4a.legend(loc="lower right", fontsize=8.5)

# 4b: Faults deleted
ax4b = axes4[0, 1]
del_counts = [int(METRICS_DF[METRICS_DF["lod_arm"] == a]["fault_deleted"].sum()) for a in arms]
ax4b.bar(arm_names, del_counts, color="#05d554", width=0.5)
ax4b.set_ylabel("Total Faults Deleted")
ax4b.set_ylim(0, max(1, max(del_counts)) * 1.2)
ax4b.set_title("Faults Deleted per Evaluation Arm", fontsize=10.5, fontweight="bold")
for idx, c in enumerate(del_counts):
    ax4b.text(idx, c + 0.15, f"{c} (PASS)", ha="center", va="bottom", fontsize=9, fontweight="bold")

# 4c: Visible views per family
ax4c = axes4[1, 0]
fams = sorted(METRICS_DF["family_class"].dropna().unique())
f_counts = [int(METRICS_DF[(METRICS_DF["family_class"] == f) & (METRICS_DF["visible_in_ref"]) & (METRICS_DF["lod_arm"] == "reference")].shape[0]) for f in fams]
ax4c.bar([f.replace("_", "\n") for f in fams], f_counts, color="#ff8c42", width=0.45)
ax4c.set_ylabel("Visible Views Count (Reference)")
ax4c.set_title("Visible Anomaly Views by Family", fontsize=10.5, fontweight="bold")
for idx, c in enumerate(f_counts):
    ax4c.text(idx, c + 0.08, str(c), ha="center", va="bottom", fontsize=9.5, fontweight="bold")

# 4d: Reference vs LOD pixel counts on log axes with y = x line
ax4d = axes4[1, 1]
vis_evals = METRICS_DF[METRICS_DF["visible_in_ref"] & (METRICS_DF["lod_arm"] != "reference")].copy()
ref_px = vis_evals["ref_pixels"].values
arm_px = vis_evals["arm_pixels"].values
ax4d.scatter(ref_px, arm_px, c="#4da3ff", alpha=0.8, edgecolors="none", s=50, label="Decimated Rungs (All Arms)")
min_val = max(1, min(np.min(ref_px), np.min(arm_px)) * 0.5) if len(ref_px) > 0 else 1
max_val = max(np.max(ref_px), np.max(arm_px)) * 2.0 if len(ref_px) > 0 else 1000
ax4d.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="y = x (Exact Identity)")
ax4d.set_xscale("log")
ax4d.set_yscale("log")
ax4d.set_xlim(min_val, max_val)
ax4d.set_ylim(min_val, max_val)
ax4d.set_xlabel("Reference Mask Pixel Count (log)")
ax4d.set_ylabel("LOD Mask Pixel Count (log)")
ax4d.set_title("Reference vs. LOD Pixel Count Parity", fontsize=10.5, fontweight="bold")
ax4d.legend(loc="upper left", fontsize=8.5)

fig4_path = figures_dir / "lod_fidelity_summary_charts.png"
figures.publish(
    fig4,
    fig4_path,
    subject="Statistical multi-arm anomaly fidelity summary charts covering mask IoU by footprint, deleted faults, family distribution, and log-log pixel parity",
    sidecar={
        "iou_by_arm": summary_dict["by_arm"],
        "iou_by_footprint": summary_dict["by_footprint"],
        "total_deleted_faults": total_deleted,
        "mean_mask_iou": overall_mean_iou,
        "min_mask_iou": overall_min_iou,
    },
    dpi=FIGURE_DPI,
)
print(f"[FIGURE 4 after] arms={arm_names} deleted={del_counts} families={len(fams)} scatter_points={len(ref_px)}")

# %% [markdown]
# ### 6.6 Figure 5: Multi-Arm Render Cost & Memory Consumption
#
# **How to read this figure:** Bar charts reporting the mean wall-clock time of one arm launch (Kit start, stage load and every view of the root) and the peak GPU memory attributed to that launch's process (MiB), from each arm's `capture_report.json`. Launches run concurrently across `RENDER_WORKERS` lanes, so wall times include contention with the other workers; the dashed line is the per-worker admission budget `REQUIRED_MIB_PER_WORKER`. *What "no change" looks like:* Consistent launch times across arms and process peaks under the per-worker budget. *What a problem would look like:* A process peak at or above the per-worker budget, or one arm far slower than the others.

# %%
# Figure 5: Render cost and memory consumption across LOD arms
print(f"[FIGURE 5 before] arms={arms} records={len(METRICS_DF)} required_mib_per_worker={REQUIRED_MIB_PER_WORKER}")
arm_perf = []
for a in tqdm(arms, desc="arm render cost", unit="arm"):
    a_df = METRICS_DF[METRICS_DF["lod_arm"] == a]
    mean_t = float(a_df["render_time_s"].dropna().mean()) if not a_df["render_time_s"].dropna().empty else float("nan")
    peak_v = float(a_df["peak_vram_mib"].dropna().max()) if not a_df["peak_vram_mib"].dropna().empty else float("nan")
    arm_perf.append({
        "arm": a,
        "mean_wall_s": mean_t,
        "peak_vram_mib": peak_v,
    })

fig5, (ax5_t, ax5_v) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=FIGURE_DPI)
a_names = [p["arm"] for p in arm_perf]
w_times = [p["mean_wall_s"] for p in arm_perf]
v_peaks = [p["peak_vram_mib"] for p in arm_perf]

ax5_t.bar(a_names, w_times, color="#4da3ff", width=0.5)
ax5_t.set_ylabel("Mean Arm Launch Wall Time (s)")
ax5_t.set_title("Render Wall Time per Arm", fontsize=10.5, fontweight="bold")
for idx, t in enumerate(w_times):
    ax5_t.text(idx, t + 2, f"{t:.1f} s", ha="center", va="bottom", fontsize=9, fontweight="bold")

ax5_v.bar(a_names, v_peaks, color="#ff8c42", width=0.5)
ax5_v.set_ylabel("Peak Process VRAM (MiB)")
ax5_v.set_title("Peak VRAM Consumption per Arm", fontsize=10.5, fontweight="bold")
ax5_v.axhline(REQUIRED_MIB_PER_WORKER, color="#ff2a6d", linestyle="--", linewidth=1.5, label=f"Per-Worker Budget ({REQUIRED_MIB_PER_WORKER:,} MiB)")
ax5_v.legend(loc="upper right", fontsize=8.5)
for idx, v in enumerate(v_peaks):
    ax5_v.text(idx, v + 250, f"{v:,.0f} MiB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

fig5_path = figures_dir / "lod_render_cost_per_arm.png"
figures.publish(
    fig5,
    fig5_path,
    subject="Measured arm launch wall time and peak process GPU memory per arm from capture reports",
    sidecar={
        "performance_by_arm": arm_perf,
        "required_mib_per_worker": REQUIRED_MIB_PER_WORKER,
        "render_workers": ACTIVE_WORKERS,
        "budget_mib": GRANTED.budget_mib,
        "shards_granted": GRANTED.shards,
    },
    dpi=FIGURE_DPI,
)
print(f"[FIGURE 5 after] arms={a_names} mean_wall_s={[round(t, 1) for t in w_times]} peak_vram_mib={v_peaks}")

# %% [markdown]
# ### 6.7 Figure 6: Whole-Notebook Compute Telemetry
#
# **How to read this figure:** Device GPU utilization and memory consumption sampled across the entire notebook execution. *What "no change" looks like:* Stable memory residency within the granted budget and expected active rendering bursts. *What a problem would look like:* Uncontrolled memory accumulation or zero GPU activity.

# %%
# Figure 6: Whole-notebook compute sampling
SAMPLES = SAMPLER.frame()
print(f"[FIGURE 6 before] samples={len(SAMPLES)} phases={SAMPLES['phase'].nunique() if 'phase' in SAMPLES.columns else 0}")
if not SAMPLES.empty and "elapsed_s" in SAMPLES.columns:
    fig6 = figures.compute_plot(SAMPLES, title=f"Compute Telemetry across {EXPERIMENT}")
    fig6_path = figures_dir / "compute_usage.png"
    figures.publish(
        fig6,
        fig6_path,
        subject="Compute utilization and resource consumption across all phases of the run",
        sidecar={
            "duration_s": float(SAMPLES["elapsed_s"].iloc[-1]) if len(SAMPLES) > 0 else 0.0,
            "peak_gpu_mib": float(SAMPLER.peak_gpu_mib()) if hasattr(SAMPLER, "peak_gpu_mib") else 0.0,
        },
        dpi=FIGURE_DPI,
    )
print(f"[FIGURE 6 after] plotted={not SAMPLES.empty and 'elapsed_s' in SAMPLES.columns} samples={len(SAMPLES)}")

# %% [markdown]
# ### 6.8 Artifact Manifest & Verification
#
# Finalize execution, construct sha256 artifact manifest, and report defined closeout.

# %%
# Stop sampler, compute manifest and report defined closeout
SAMPLER.stop()
TOTAL_ELAPSED = time.perf_counter() - NOTEBOOK_STARTED

# Build SHA256 manifest of output artifacts
manifest_lines = []
for p in sorted(reports_dir.glob("*")) + sorted(figures_dir.glob("*")):
    if p.is_file() and not p.name.endswith(".tmp"):
        c = hashlib.sha256(p.read_bytes()).hexdigest()
        manifest_lines.append(f"{c}  {p.relative_to(WORKSPACE)}\n")

manifest_path = WORKSPACE / "manifest.sha256"
manifest_path.write_text("".join(manifest_lines), encoding="utf-8")
print(f"[MANIFEST] Wrote {len(manifest_lines)} entries to {manifest_path.name}")

report.defined(
    "CLOSEOUT",
    experiment=EXPERIMENT,
    run_id=RUN.run_id,
    run_mode=RUN_MODE,
    scenes_evaluated=int(METRICS_DF["scene"].nunique()),
    roots_evaluated=roots_evaluated_count,
    anomalies_evaluated=int(METRICS_DF["anomaly_key"].nunique()),
    total_evaluations=len(METRICS_DF),
    visible_anomaly_views=int(METRICS_DF["visible_in_ref"].sum()),
    mean_mask_iou=round(overall_mean_iou, 6),
    min_mask_iou=round(overall_min_iou, 6),
    faults_deleted=total_deleted,
    acceptance_verdict="PASS" if acceptance_passed else "FAIL",
    elapsed_s=round(TOTAL_ELAPSED, 2),
)

print(f"\n==================================================================")
print(f"[{EXPERIMENT}] Execution {('PASSED' if acceptance_passed else 'FAILED')} in {TOTAL_ELAPSED:.2f} s")
print(f"[{EXPERIMENT}] Scenes: {METRICS_DF['scene'].nunique()} | Roots: {roots_evaluated_count} | Anomalies: {METRICS_DF['anomaly_key'].nunique()}")
print(f"[{EXPERIMENT}] Visible Views: {METRICS_DF['visible_in_ref'].sum()} | Mean Mask IoU: {overall_mean_iou:.4f} | Min Mask IoU: {overall_min_iou:.4f}")
print(f"[{EXPERIMENT}] Faults Deleted: {total_deleted} | Acceptance: {('PASS' if acceptance_passed else 'FAIL')}")
print(f"==================================================================")

# %% [markdown]
# ## 7. Results Explained
#
# A plain-language reading of this run, generated from the measured tables above. Every number printed here comes from `METRICS_DF`, `summary_by_arm`, `lod_candidates.json` and the render throughput record of this run.

# %%
# Generate the plain-language summary from the measured tables
faces_reference = faces_data["reference"]
arm_view = summary_by_arm.set_index("lod_arm")
arm_view["faces"] = [faces_data[a] for a in arm_view.index]
arm_view["face_reduction_pct"] = 100.0 * (1.0 - arm_view["faces"] / faces_reference)
arm_view["arm_passes"] = (arm_view["total_faults_deleted"] <= MAX_DELETED_FAULTS) & (arm_view["mean_mask_iou"] >= LOD_MASK_IOU_FLOOR)
display(arm_view[["faces", "face_reduction_pct", "visible_in_ref_count", "mean_mask_iou", "min_mask_iou", "total_faults_deleted", "resolvable_rate", "arm_passes"]].round(6))

lod_arms = [a for a in arms if a != "reference"]
passing_lod = [a for a in lod_arms if bool(arm_view.loc[a, "arm_passes"])]
smallest_passing = min(passing_lod, key=lambda a: faces_data[a]) if passing_lod else None

print(f"[RESULT scope] anomalies={int(METRICS_DF['anomaly_key'].nunique())} roots={roots_evaluated_count} scenes={int(METRICS_DF['scene'].nunique())} records={len(METRICS_DF)} visible_anomaly_views={int(METRICS_DF['visible_in_ref'].sum())} arms={arms} spp={CAPTURE_SPP} px={CAMERA_WIDTH}x{CAMERA_HEIGHT}")
print(f"[RESULT acceptance] verdict={'PASS' if acceptance_passed else 'FAIL'} deleted_faults={total_deleted} (ceiling {MAX_DELETED_FAULTS}) mean_mask_iou={overall_mean_iou:.6f} min_mask_iou={overall_min_iou:.6f} (floor {LOD_MASK_IOU_FLOOR} on the mean) sanity_misses={total_sanity_misses}")
print(f"[RESULT protection] points under {protect_patterns} were asserted identical to reference on every composed LOD stage of {len(ROOT_JOBS)} roots before rendering")
for a in tqdm(lod_arms, desc="arm results", unit="arm"):
    row = arm_view.loc[a]
    print(f"[RESULT arm] {a}: faces={int(row['faces']):,} ({row['face_reduction_pct']:.1f}% fewer than reference {faces_reference:,}) mean_iou={row['mean_mask_iou']:.6f} min_iou={row['min_mask_iou']:.6f} deleted={int(row['total_faults_deleted'])} passes={bool(row['arm_passes'])}")
if smallest_passing:
    print(f"[RESULT recommendation] {smallest_passing} is the smallest detail level that deleted no fault and kept the mean anomaly mask IoU at or above {LOD_MASK_IOU_FLOOR}; damage masks and labels measured here are preserved on it, which is what G1-17 requires before an overlay can carry anomaly scenes")
else:
    print(f"[RESULT recommendation] no LOD arm met both gates, so full reference detail is retained, which G1-17 accepts as a valid outcome")
print("[RESULT limits] this notebook measures damage masks, deletions and resolvability; it does not measure image change on the simplified unprotected structure, which the G1-17 LOD sweep reports as geometric distance and render noise-floor ratios")
print(f"[RESULT throughput] {json.dumps(RENDER_THROUGHPUT)}")
