# %% [markdown]
# # Mission Scene Validation V1
#
# Render fidelity and regression study, experiment `mission_scene_validation_v1`, task card G1-14. The run renders the declared validation views of each target release through the published `mission_scene` root, once per target and scenario combination the package records, under RTX path tracing at the published validation frame. It writes one sidecar per frame, a per-view quality and disposition table, the comparison of the healthy combinations with the frames each release ships, the difference each damage scenario makes against a measured repeat floor, and a throughput table. Protocol `research/studies/render_fidelity_regression/protocols/mission_scene_validation_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Package & Declared Views](#3-package--declared-views)
# - [4. Launch Plan & Session Roots](#4-launch-plan--session-roots)
# - [5. Rendering](#5-rendering)
# - [6. Sidecars, Buffers & Dispositions](#6-sidecars-buffers--dispositions)
# - [7. Comparisons](#7-comparisons)
# - [8. Throughput](#8-throughput)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness and the capture library the launches go through.

# %%
# imports
import hashlib  # file digests
import json  # records and sidecars
import os  # environment knobs and attempt binding
import platform  # runtime identity
import re  # release root names
import shutil  # evicting a cache entry from a degraded launch
import sys  # interpreter identity
import time  # wall-clock
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays
import pandas as pd  # tables
from IPython.display import display  # dataframe display
from pxr import Sdf, Usd, UsdGeom, UsdLux  # session roots over the published root and the inspector's lights

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, imagecompare, perf, renders, renderstage, report, run, telemetry  # harness

try:
    import cupy as cp  # device arrays for per-pixel statistics
    from cupyx.scipy import ndimage as cp_ndimage  # device filters for structural similarity
except ImportError:
    cp = None
    cp_ndimage = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "mission_scene_validation_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The launches run as container steps inside this allocation and the per-pixel work of this notebook runs on the same granted device. A missing device stops the run here.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids):
    raise RuntimeError(f"no granted device (in_allocation={GRANTED.in_allocation}); run inside a shard grant")
if cp is None:
    raise RuntimeError("cupy is absent from this kernel; the per-pixel statistics of this run belong on the granted device")
xp = cp
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=GRANTED.device_uuids[0], array_module=xp.__name__)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt allocated for this experiment and seeds every library from the project seed.

# %%
# bind the run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
cp.random.seed(run.PROJECT_SEED)
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler bound to the granted device
SAMPLER = telemetry.Sampler(interval_s=float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5")), device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every input and tunable from the common layer and this experiment's layer, frozen before anything renders. A reviewer changes any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
PACKAGE = Path(K("MSV_PACKAGE", "/data/shared/assets/digital_twin/mission_scene/versions/v3"))
RELEASE_ROOT_PATTERN = re.compile(K("MSV_RELEASE_ROOT_PATTERN", r"_inspect_scene_v[0-9_]+\.usda$"))
ALL_PRESET_COMBINATIONS = K("MSV_ALL_PRESET_COMBINATIONS", "jwst:healthy,roman:", config.as_str_list)
SCENARIO_PRESET = K("MSV_SCENARIO_PRESET", "mirror_specular")
REPEAT_COMBINATION = K("MSV_REPEAT_COMBINATION", "jwst:healthy")
ABLATION_COMBINATION = K("MSV_ABLATION_COMBINATION", "jwst:healthy", note="combination rendered under the scenario preset with the inspector deactivated and with only its lights deactivated, to attribute what the mission root changes in the target")
BASELINE_SCENARIO = K("MSV_BASELINE_SCENARIO", "healthy")
VIEW_NAMES = K("MSV_VIEW_NAMES", "", config.as_str_list, test=K("MSV_VIEW_NAMES_TEST", "mirror_face_on", config.as_str_list))
MIN_VIEWS = K("MSV_MIN_VIEWS", 12, int, test=K("MSV_MIN_VIEWS_TEST", 1, int), units="views")
MIN_WIDTH = K("MSV_MIN_WIDTH", 1920, int, units="px")
MIN_HEIGHT = K("MSV_MIN_HEIGHT", 1080, int, units="px")
WIDTH = K("MSV_WIDTH", 1920, int, units="px")
HEIGHT = K("MSV_HEIGHT", 1080, int, units="px")
TOTAL_SPP = K("MSV_TOTAL_SPP", 128, int, units="samples")
VARIANT_PRIM = K("MSV_VARIANT_PRIM", "/World/Environment")
VARIANT_SET = K("MSV_VARIANT_SET", "lighting")
INSPECTOR_ROOT = K("MSV_INSPECTOR_ROOT", "/World/Inspector")
ANNOTATORS = K("MSV_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
CAPTURE_WORKERS = K("MSV_CAPTURE_WORKERS", 2, int, units="workers")
REQUIRED_MIB = K("MSV_REQUIRED_MIB", 8400, int, units="MiB")
CAPTURE_TIMEOUT_S = K("MSV_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
CACHE_ENABLED = K("MSV_CACHE_ENABLED", True, config.as_bool)
CACHE_FAMILY = K("MSV_CACHE_FAMILY", "mission_validation", note="the Kit shader cache family every launch of one target shares per worker lane (D-apmc5-077)")
MAX_WARMUP_S = K("MSV_MAX_WARMUP_S", 60.0, float, units="s")
DEGRADED_RELAUNCHES = K("MSV_DEGRADED_RELAUNCHES", 1, int, units="relaunches")
DARK_QUANTA = K("MSV_DARK_QUANTA", 1.0, float, units="quanta")
LIT_MIN_FRACTION = K("MSV_LIT_MIN_FRACTION", 0.02, float, units="fraction")
DETECT_RATIO = K("MSV_DETECT_RATIO", 3.0, float, units="ratio")
POSE_ATOL = K("MSV_POSE_ATOL", 1e-6, float, units="scene units")
UNIT_RTOL = K("MSV_UNIT_RTOL", 1e-6, float, units="ratio")
THUMBNAIL_STRIDE = K("MSV_THUMBNAIL_STRIDE", 4, int, units="px")
FIGURE_DPI = K("MSV_FIGURE_DPI", 150, int, units="dpi")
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
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "stages", "renders", "logs"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
print(f"[PARAMS thresholds] dark_quanta={DARK_QUANTA} lit_min_fraction={LIT_MIN_FRACTION} detect_ratio={DETECT_RATIO} min_views={MIN_VIEWS} min_frame={MIN_WIDTH}x{MIN_HEIGHT} pose_atol={POSE_ATOL} unit_rtol={UNIT_RTOL} capture_timeout_s={CAPTURE_TIMEOUT_S} cache_enabled={CACHE_ENABLED}")
print(f"[PARAMS] mode={RUN_MODE} package={PACKAGE} all_preset_combinations={ALL_PRESET_COMBINATIONS} scenario_preset={SCENARIO_PRESET} repeat={REPEAT_COMBINATION} views={VIEW_NAMES or 'all declared'} {WIDTH}x{HEIGHT} spp={TOTAL_SPP} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")

# %% [markdown]
# ## 3. Package & Declared Views
#
# ### 3.1 Package Identity
#
# The run names the version folder it read, checks the root against its recorded digest, and reads the combinations the package records.

# %%
# read the package records
SAMPLER.set_phase("package")
PUBLICATION = json.loads((PACKAGE / "PUBLICATION.json").read_text(encoding="utf-8"))
CHECKS = json.loads((PACKAGE / "CHECKS.json").read_text(encoding="utf-8"))
ROOT = PACKAGE / CHECKS["root"]
PACKAGE_CHECKS = pd.read_csv(PACKAGE / "CHECKS.csv")
IDENTITY = {"package": str(PACKAGE), "manifest_sha256": PUBLICATION.get("manifest_sha256"), "root": ROOT.name, "root_sha256": hashlib.sha256(ROOT.read_bytes()).hexdigest(), "root_sha256_recorded": CHECKS["root_sha256"]}
COMBINATIONS = [(row.target, row.scenario if isinstance(row.scenario, str) and row.scenario else "") for row in PACKAGE_CHECKS.itertuples(index=False)]
display(pd.DataFrame([IDENTITY]).T.rename(columns={0: "value"}))
display(PACKAGE_CHECKS)
print(f"[PACKAGE] root={ROOT} sha_matches={IDENTITY['root_sha256'] == IDENTITY['root_sha256_recorded']} combinations={len(COMBINATIONS)} recorded_passed={bool(PACKAGE_CHECKS['passed'].all())}")

# %% [markdown]
# ### 3.2 Release Roots
#
# Each target variant of the mission root composes one pinned target release. Its folder holds the declared validation views and the frames the release ships.

# %%
# find the release each target variant composes
def open_combination(target: str, scenario: str) -> Usd.Stage:
    """Open the published root with the target and scenario selected on the session layer."""
    stage = Usd.Stage.Open(str(ROOT), Usd.Stage.LoadAll)
    world = stage.GetPrimAtPath("/World")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        world.GetVariantSets().GetVariantSet("target").SetVariantSelection(target)
        if scenario:
            world.GetVariantSets().GetVariantSet("scenario").SetVariantSelection(scenario)
    return stage


RELEASES = {}
stage = report.start("RELEASES", targets=len({t for t, _ in COMBINATIONS}))
for target in report.track(stage, sorted({t for t, _ in COMBINATIONS})):
    composed = open_combination(target, "")
    roots = sorted({layer.realPath for layer in composed.GetUsedLayers() if layer.realPath and RELEASE_ROOT_PATTERN.search(Path(layer.realPath).name)})
    if len(roots) != 1:
        raise RuntimeError(f"target {target} composes {len(roots)} release roots matching {RELEASE_ROOT_PATTERN.pattern}: {roots}")
    RELEASES[target] = {"root": Path(roots[0]), "folder": Path(roots[0]).parent, "views_dir": Path(roots[0]).parent / "validation_renders", "presets": list(composed.GetPrimAtPath(VARIANT_PRIM).GetVariantSets().GetVariantSet(VARIANT_SET).GetVariantNames())}
    stage.step(target=target, release=RELEASES[target]["folder"], presets=",".join(RELEASES[target]["presets"]))
ROOT_STAGE = Usd.Stage.Open(str(ROOT), load=Usd.Stage.LoadNone)
ROOT_METERS_PER_UNIT = UsdGeom.GetStageMetersPerUnit(ROOT_STAGE)
ROOT_UP_AXIS = UsdGeom.GetStageUpAxis(ROOT_STAGE)
stage.done("MEASURED", releases={t: str(r["folder"]) for t, r in RELEASES.items()}, meters_per_unit=ROOT_METERS_PER_UNIT, up_axis=ROOT_UP_AXIS)

# %% [markdown]
# ### 3.3 Declared Views
#
# The declared views are the ones each release rendered for its own validation set. Every pose, lens and calibrated exposure time is read from the release's capture reports, and each report's exposure contract is checked against the frozen knobs.

# %%
# read the declared views of every release preset
def declared_views(target: str) -> tuple[dict[str, list[dict]], dict[str, str], list[dict]]:
    """The declared views of one release per preset, the view each preset's exposure was calibrated on, and one table row per view."""
    by_preset, calibration, rows = {}, {}, []
    for report_path in sorted(RELEASES[target]["views_dir"].glob("*/capture_report.json")):
        preset = report_path.parent.name
        payload = renders.read_capture_report(report_path)
        calibration[preset] = f"{preset}__{payload['exposure']['calibration_view']}"
        views = []
        for capture in payload["captures"]:
            # the calibration view always renders, because the exposure probe meters it
            if VIEW_NAMES and capture["view"] not in VIEW_NAMES and capture["view"] != payload["exposure"]["calibration_view"]:
                continue
            exposure_block = capture["exposure"]
            mismatch = {key: (exposure_block[key], expected) for key, expected in (("tonemap_op", EXPOSURE_TONEMAP_OP), ("film_iso", EXPOSURE_FILM_ISO), ("f_number", EXPOSURE_F_NUMBER), ("responsivity", EXPOSURE_RESPONSIVITY), ("srgb_to_gamma", EXPOSURE_SRGB_TO_GAMMA)) if exposure_block[key] != expected}
            if mismatch or bool(capture["denoiser"]) != RENDER_DENOISER or capture["renderer"] != "PathTracing":
                raise RuntimeError(f"{report_path} view {capture['view']} was rendered under a different contract: {mismatch} denoiser={capture['denoiser']} renderer={capture['renderer']}")
            view = {"name": f"{preset}__{capture['view']}", "position": capture["position"], "look_at": capture["look_at"], "exposure_time_s": float(exposure_block["exposure_time_s"]), "focal_length_mm": float(capture["focal_length_mm"]), "horizontal_aperture_mm": float(capture["horizontal_aperture_mm"]), "variant": {"set": VARIANT_SET, "selection": preset}}
            if capture.get("up"):
                view["up"] = capture["up"]
            views.append(view)
            rows.append({"target": target, "preset": preset, "view": capture["view"], "exposure_time_s": view["exposure_time_s"], "focal_length_mm": view["focal_length_mm"], "shipped_spp": capture["total_spp"], "shipped_px": f"{capture['width']}x{capture['height']}", "report": str(report_path)})
        by_preset[preset] = views
    if not by_preset:
        raise RuntimeError(f"no capture reports under {RELEASES[target]['views_dir']}")
    return by_preset, calibration, rows


VIEWS, CALIBRATION, view_rows = {}, {}, []
stage = report.start("VIEWS", targets=len(RELEASES), names=",".join(VIEW_NAMES) or "all")
for target in report.track(stage, list(RELEASES)):
    VIEWS[target], CALIBRATION[target], rows = declared_views(target)
    view_rows += rows
    stage.step(target=target, presets=len(VIEWS[target]), views_per_preset={p: len(v) for p, v in VIEWS[target].items()})
VIEW_TABLE = pd.DataFrame(view_rows)
RUN.write_text(RUN.dir("tables") / "declared_views.csv", VIEW_TABLE.to_csv(index=False), role="table")
display(VIEW_TABLE.groupby(["target", "preset"], as_index=False).agg(views=("view", "count"), exposure_time_s=("exposure_time_s", "first"), shipped_spp=("shipped_spp", "first"), shipped_px=("shipped_px", "first")))
stage.done("MEASURED", views=len(VIEW_TABLE), calibration=CALIBRATION)

# %% [markdown]
# ## 4. Launch Plan & Session Roots
#
# ### 4.1 Launch Plan
#
# One launch renders one combination under one lighting preset. The combinations named for every preset render all three; every other combination renders the scenario preset. One combination renders a second time under that preset, so the run measures its own repeat floor.

# %%
# lay out one launch per combination and preset
def combination_key(target: str, scenario: str) -> str:
    """The configuration spelling of one combination."""
    return f"{target}:{scenario}"


LAUNCHES = {}
stage = report.start("LAUNCH PLAN", combinations=len(COMBINATIONS), all_presets=",".join(ALL_PRESET_COMBINATIONS), scenario_preset=SCENARIO_PRESET)
for target, scenario in report.track(stage, COMBINATIONS, total=len(COMBINATIONS)):
    presets = RELEASES[target]["presets"] if combination_key(target, scenario) in ALL_PRESET_COMBINATIONS else [SCENARIO_PRESET]
    for preset in presets:
        if preset not in VIEWS[target]:
            raise RuntimeError(f"release of {target} declares no views for preset {preset}; declared {sorted(VIEWS[target])}")
        LAUNCHES[f"{target}__{scenario or 'release'}__{preset}"] = {"target": target, "scenario": scenario, "preset": preset, "role": "set"}
    stage.step(target=target, scenario=scenario or "release", presets=",".join(presets))
repeat_target, repeat_scenario = REPEAT_COMBINATION.split(":", 1)
if (repeat_target, repeat_scenario) not in COMBINATIONS:
    raise RuntimeError(f"repeat combination {REPEAT_COMBINATION} is not one the package records: {COMBINATIONS}")
REPEAT_OF = f"{repeat_target}__{repeat_scenario or 'release'}__{SCENARIO_PRESET}"
LAUNCHES[f"{REPEAT_OF}__repeat"] = {"target": repeat_target, "scenario": repeat_scenario, "preset": SCENARIO_PRESET, "role": "repeat"}
# the release root rendered in the same job separates what the mission root adds from what changed since the release shipped
for target in RELEASES:
    LAUNCHES[f"{target}__release_root__{SCENARIO_PRESET}__control"] = {"target": target, "scenario": "", "preset": SCENARIO_PRESET, "role": "control"}
ablation_target, ablation_scenario = ABLATION_COMBINATION.split(":", 1)
if (ablation_target, ablation_scenario) not in COMBINATIONS:
    raise RuntimeError(f"ablation combination {ABLATION_COMBINATION} is not one the package records: {COMBINATIONS}")
ABLATION_OF = f"{ablation_target}__{ablation_scenario or 'release'}__{SCENARIO_PRESET}"
for ablation in ("no_inspector", "no_inspector_lights"):
    LAUNCHES[f"{ABLATION_OF}__{ablation}"] = {"target": ablation_target, "scenario": ablation_scenario, "preset": SCENARIO_PRESET, "role": "ablation", "ablation": ablation}
PLAN = pd.DataFrame([{"launch": name, **spec, "views": len(VIEWS[spec["target"]][spec["preset"]]), "calibration_view": CALIBRATION[spec["target"]][spec["preset"]]} for name, spec in LAUNCHES.items()])
RUN.write_text(RUN.dir("tables") / "launch_plan.csv", PLAN.to_csv(index=False), role="table")
display(PLAN)
stage.done("MEASURED", launches=len(PLAN), frames=int(PLAN["views"].sum()), set_frames=int(PLAN.loc[PLAN["role"] == "set", "views"].sum()), repeat_of=REPEAT_OF)

# %% [markdown]
# ### 4.2 Session Roots
#
# One session root per combination sublayers the published root and selects the target and the scenario. The lighting preset is selected per view by the capture program, so a session root serves every preset of its combination.

# %%
# write one session root per combination over the published root
def session_root(target: str, scenario: str, ablation: str = "") -> Path:
    """A layer that sublayers the published root, restates its stage metadata, selects the target and scenario variants, and deactivates the inspector or its lights for an ablation."""
    path = RUN.dir("stages") / f"{target}__{scenario or 'release'}{'__' + ablation if ablation else ''}.usda"
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = [str(ROOT)]
    stage = Usd.Stage.Open(layer)
    # stage metadata comes from the root layer only, so a sublayering session root must restate the published units and axis
    UsdGeom.SetStageMetersPerUnit(stage, ROOT_METERS_PER_UNIT)
    UsdGeom.SetStageUpAxis(stage, ROOT_UP_AXIS)
    world = stage.GetPrimAtPath("/World")
    stage.SetDefaultPrim(world)
    world.GetVariantSets().GetVariantSet("target").SetVariantSelection(target)
    if scenario:
        world.GetVariantSets().GetVariantSet("scenario").SetVariantSelection(scenario)
    if ablation == "no_inspector":
        stage.OverridePrim(INSPECTOR_ROOT).SetActive(False)
    elif ablation == "no_inspector_lights":
        # every light under the inspector, found in the composed stage rather than listed
        lights = [p.GetPath() for p in Usd.PrimRange(stage.GetPrimAtPath(INSPECTOR_ROOT)) if p.HasAPI(UsdLux.LightAPI)]
        if not lights:
            raise RuntimeError(f"no lights under {INSPECTOR_ROOT} to deactivate")
        for light in lights:
            stage.OverridePrim(light).SetActive(False)
        print(f"[ABLATION] {path.name} deactivated lights={[str(x) for x in lights]}")
    elif ablation:
        raise ValueError(f"unknown ablation {ablation}")
    layer.Save()
    return path


STAGES, stage_rows = {}, []
stage = report.start("SESSION ROOTS", combinations=len(COMBINATIONS))
for target, scenario in report.track(stage, COMBINATIONS):
    path = session_root(target, scenario)
    reopened = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    inspector = reopened.GetPrimAtPath(INSPECTOR_ROOT)
    row = {"target": target, "scenario": scenario, "stage": path.name, "meters_per_unit": UsdGeom.GetStageMetersPerUnit(reopened), "up_axis": UsdGeom.GetStageUpAxis(reopened), "inspector": bool(inspector and inspector.IsValid()), "prims": sum(1 for _ in reopened.Traverse())}
    if row["meters_per_unit"] != ROOT_METERS_PER_UNIT or row["up_axis"] != ROOT_UP_AXIS or not row["inspector"]:
        raise RuntimeError(f"session root {path} does not restate the published root: {row}")
    STAGES[(target, scenario)] = path
    stage_rows.append(row)
    RUN.register(path, role="usd")
    stage.step(**row)
ABLATION_STAGES = {}
for name, spec in LAUNCHES.items():
    if spec["role"] != "ablation":
        continue
    path = session_root(spec["target"], spec["scenario"], spec["ablation"])
    reopened = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    inspector = reopened.GetPrimAtPath(INSPECTOR_ROOT)
    active_lights = [p for p in Usd.PrimRange(inspector) if p.HasAPI(UsdLux.LightAPI) and p.IsActive()] if inspector and inspector.IsActive() else []
    row = {"target": spec["target"], "scenario": spec["scenario"], "stage": path.name, "meters_per_unit": UsdGeom.GetStageMetersPerUnit(reopened), "up_axis": UsdGeom.GetStageUpAxis(reopened), "inspector": bool(inspector and inspector.IsActive()), "prims": sum(1 for _ in reopened.Traverse()), "active_inspector_lights": len(active_lights)}
    if spec["ablation"] == "no_inspector" and row["inspector"] or spec["ablation"] == "no_inspector_lights" and (not row["inspector"] or active_lights):
        raise RuntimeError(f"ablation stage {path} does not hold its ablation: {row}")
    ABLATION_STAGES[name] = path
    stage_rows.append(row)
    RUN.register(path, role="usd")
    stage.step(**row)
STAGE_TABLE = pd.DataFrame(stage_rows)
display(STAGE_TABLE)
stage.done("MEASURED", stages=len(STAGES), ablation_stages=len(ABLATION_STAGES))

# %% [markdown]
# ## 5. Rendering
#
# ### 5.1 Admission
#
# The budget is asserted before the first capture. A shortfall stops the run and never trims views, samples or resolution.

# %%
# assert the grant holds the configured launch owners
allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} concurrent mission scene capture(s) at {WIDTH}x{HEIGHT}")
print(f"[ADMISSION] workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB * CAPTURE_WORKERS} granted_mib={GRANTED.budget_mib} launches={len(LAUNCHES)}")

# %% [markdown]
# ### 5.2 Lane Warm-Up
#
# A Kit launch whose shader cache is cold spends minutes compiling before its first frame, and a cold start has been found to move pixels (D-apmc5-041). Every launch of one target therefore shares a shader cache per worker lane (D-apmc5-077), and each lane is warmed first by one discarded launch on the target's calibration view.

# %%
# warm each worker lane's shader cache per target with a discarded launch
SAMPLER.set_phase("warmup")


def start_spans(payload: dict) -> dict[str, float | None]:
    """Seconds one launch spent in its shader warm-up and stage load NVTX ranges."""
    spans = {row["range"]: float(row["total_s"]) for row in (payload.get("nvtx") or [])}
    return {"shader_warmup_s": spans.get("shader_warmup"), "stage_load_s": spans.get("stage_load")}


def normal_start(spans: dict[str, float | None]) -> bool:
    """A launch started normally when both start ranges were recorded and neither exceeded the ceiling."""
    return all(value is not None and value <= MAX_WARMUP_S for value in spans.values())


WARMUP_ROWS = []
stage = report.start("LANE WARMUP", targets=len(RELEASES), lanes=CAPTURE_WORKERS, max_warmup_s=MAX_WARMUP_S, family=CACHE_FAMILY)
for target in report.track(stage, list(RELEASES), total=len(RELEASES)):
    calibration_name = CALIBRATION[target][SCENARIO_PRESET]
    calibration = [view for view in VIEWS[target][SCENARIO_PRESET] if view["name"] == calibration_name]
    scenario = next(s for t, s in COMBINATIONS if t == target)
    # as many warm-up launches as lanes run at once, so each takes a distinct lane
    warmups = {f"warmup__{target}__{lane}": {
        "name": f"mission_warmup_{target}_{lane}", "stage_path": STAGES[(target, scenario)], "views": calibration, "out_dir": RUN.dir("renders") / "warmup" / f"{target}_{lane}", "log_path": RUN.dir("logs") / f"warmup_{target}_{lane}.log",
        "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": K.values(), "exposure_mode": "fixed", "exposure_time_s": float(calibration[0]["exposure_time_s"]), "calibration_view": calibration_name,
        "annotators": ANNOTATORS, "timeout_s": CAPTURE_TIMEOUT_S, "cache": None, "extra_flags": ["--variant-prim", VARIANT_PRIM], "cache_family": f"{CACHE_FAMILY}_{target}",
    } for lane in range(CAPTURE_WORKERS)}
    for key, result in renderstage.capture_many(warmups, workers=CAPTURE_WORKERS).items():
        WARMUP_ROWS.append({"launch": key, "target": target, "status": result.status, "elapsed_s": round(result.elapsed_s, 1), **start_spans(result.report)})
WARMUP = pd.DataFrame(WARMUP_ROWS)
RUN.write_text(RUN.dir("tables") / "lane_warmup.csv", WARMUP.to_csv(index=False), role="table")
display(WARMUP)
stage.done("MEASURED", launches=len(WARMUP), measured=int((WARMUP["status"] == "MEASURED").sum()))

# %% [markdown]
# ### 5.3 Path-Traced Captures
#
# Each launch is one Kit start as a container step, at the release's calibrated exposure for its preset with the exposure probe on the preset's calibration view. Independent launches run concurrently up to the configured owner count, and a finished launch is reused from the attempt's capture cache on a resumed run. A launch whose shader warm-up or stage load exceeds the ceiling is evicted from the cache and rendered again, up to the configured number of rounds.

# %%
# render every launch as an in-allocation container step
SAMPLER.set_phase("capture")
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
REQUESTS = {}
stage = report.start("CAPTURE", launches=len(LAUNCHES), workers=CAPTURE_WORKERS, px=f"{WIDTH}x{HEIGHT}", total_spp=TOTAL_SPP)
for name, spec in LAUNCHES.items():
    views = VIEWS[spec["target"]][spec["preset"]]
    REQUESTS[name] = {
        "name": f"mission_{name}", "stage_path": RELEASES[spec["target"]]["root"] if spec["role"] == "control" else ABLATION_STAGES[name] if spec["role"] == "ablation" else STAGES[(spec["target"], spec["scenario"])], "views": views, "out_dir": RUN.dir("renders") / name, "log_path": RUN.dir("logs") / f"capture_{name}.log",
        "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": K.values(), "exposure_mode": "fixed", "exposure_time_s": float(views[0]["exposure_time_s"]), "calibration_view": CALIBRATION[spec["target"]][spec["preset"]],
        "annotators": ANNOTATORS, "timeout_s": CAPTURE_TIMEOUT_S, "cache": CACHE, "extra_flags": ["--variant-prim", VARIANT_PRIM], "cache_family": f"{CACHE_FAMILY}_{spec['target']}",
    }
print(f"[CAPTURE before] launches={len(REQUESTS)} workers={CAPTURE_WORKERS} frames={sum(len(r['views']) for r in REQUESTS.values())} cache={CACHE.root} enabled={CACHE_ENABLED} family={CACHE_FAMILY} first={list(REQUESTS)[:3]}", flush=True)
CAPTURE_STARTED = time.perf_counter()
RESULTS = renderstage.capture_many(REQUESTS, workers=CAPTURE_WORKERS)
RELAUNCHED = {}
for round_index in range(DEGRADED_RELAUNCHES):
    degraded = [key for key, result in RESULTS.items() if result.status == "MEASURED" and not normal_start(start_spans(result.report))]
    if not degraded:
        break
    print(f"[CAPTURE degraded] round={round_index + 1}/{DEGRADED_RELAUNCHES} launches={len(degraded)} names={','.join(degraded)} max_warmup_s={MAX_WARMUP_S}", flush=True)
    for key in degraded:
        entry = CACHE.root / RESULTS[key].cache_key[: cache.KEY_PREFIX_CHARS]
        if RESULTS[key].cache_key and entry.is_dir():
            shutil.rmtree(entry)
            print(f"[CACHE evict] key={RESULTS[key].cache_key[:16]} launch={key} path={entry} reason=abnormal_start", flush=True)
        RELAUNCHED[key] = RELAUNCHED.get(key, 0) + 1
    RESULTS.update(renderstage.capture_many({key: REQUESTS[key] for key in degraded}, workers=CAPTURE_WORKERS))
CAPTURE_ELAPSED_S = time.perf_counter() - CAPTURE_STARTED
launch_rows = []
for name, result in report.track(stage, list(RESULTS.items()), total=len(RESULTS)):
    spans = start_spans(result.report)
    launch_rows.append({"launch": name, **LAUNCHES[name], "status": result.status, "views": result.report.get("views", 0), "views_requested": len(REQUESTS[name]["views"]), "failure": result.report.get("failure"), "seconds": round(result.elapsed_s, 1), "relaunched": RELAUNCHED.get(name, 0), **spans, "normal_start": normal_start(spans) if result.status == "MEASURED" else None, "report": str(result.report_path)})
LAUNCH_TABLE = pd.DataFrame(launch_rows)
RUN.write_text(RUN.dir("tables") / "launches.csv", LAUNCH_TABLE.to_csv(index=False), role="table")
display(LAUNCH_TABLE.drop(columns=["report"]))
FAILED_LAUNCHES = LAUNCH_TABLE[~LAUNCH_TABLE["status"].isin(["MEASURED", "CACHED"])]
stage.done("MEASURED" if not len(FAILED_LAUNCHES) else "FAILED", launches=len(LAUNCH_TABLE), measured=int((LAUNCH_TABLE["status"] == "MEASURED").sum()), cached=int((LAUNCH_TABLE["status"] == "CACHED").sum()), failed=len(FAILED_LAUNCHES), relaunched=len(RELAUNCHED), elapsed_s=round(CAPTURE_ELAPSED_S, 1))
if len(FAILED_LAUNCHES):
    raise RuntimeError(f"capture launches did not complete: {FAILED_LAUNCHES[['launch', 'status', 'failure']].to_dict(orient='records')}; see the capture logs under {RUN.dir('logs')}")

# %% [markdown]
# ## 6. Sidecars, Buffers & Dispositions
#
# ### 6.1 Per-View Table
#
# Every view of every launch is read back from disk: its sidecar, every requested buffer, the camera it was rendered with, the samples it reached, and its luminance on the device. A frame whose colour buffer is all zero was not rendered. A frame that is dark is told apart from that by its geometry: depth and labels are present and the dark pixels lie on labelled surfaces.

# %%
# read every view back and measure it on the device
SAMPLER.set_phase("views")
REQUIRED_BUFFERS = set(ANNOTATORS.split(","))
SIDECAR_FIELDS = ("renderer", "total_spp", "accumulation", "timing", "device_memory", "exposure", "camera_to_world", "stage", "variant", "buffers", "rgb_stats", "semantic")
LUMA_WEIGHTS = xp.asarray(np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
DARK_LEVEL = DARK_QUANTA / 255.0
LUMA, INSPECTOR_MASK, THUMBNAILS, view_rows = {}, {}, {}, []
stage = report.start("VIEW READBACK", launches=len(LAUNCHES), device=GRANTED.device_uuids[0])
for name, spec in report.track(stage, list(LAUNCHES.items()), total=len(LAUNCHES)):
    out_dir = RESULTS[name].out_dir
    for view in VIEWS[spec["target"]][spec["preset"]]:
        row = {"launch": name, "target": spec["target"], "scenario": spec["scenario"], "preset": spec["preset"], "role": spec["role"], "view": view["name"].split("__", 1)[1]}
        sidecar_path = out_dir / f"{view['name']}.sidecar.json"
        row["sidecar_present"] = sidecar_path.is_file()
        if not row["sidecar_present"]:
            view_rows.append({**row, "disposition": "failed", "reason": "sidecar absent"})
            continue
        loaded = renders.load_view(out_dir, view["name"])
        sidecar = loaded["sidecar"]
        row["sidecar_missing_fields"] = ",".join(f for f in SIDECAR_FIELDS if f not in sidecar)
        row["buffers_missing"] = ",".join(sorted(REQUIRED_BUFFERS - set(loaded["arrays"])))
        row["buffer_shapes_ok"] = all(a.shape[:2] == (HEIGHT, WIDTH) for a in loaded["arrays"].values())
        row["width"], row["height"] = int(sidecar["width"]), int(sidecar["height"])
        row["renderer"] = sidecar["renderer"]
        row["requested_spp"], row["effective_spp"] = int(sidecar["accumulation"]["requested_spp"]), int(sidecar["accumulation"]["effective_spp"])
        row["render_s"], row["view_total_s"] = float(sidecar["timing"]["render_s"]), float(sidecar["timing"]["view_total_s"])
        row["process_mib"] = float(sidecar["device_memory"].get("process_mib") or np.nan)
        row["exposure_time_s"] = float(sidecar["exposure"]["exposure_time_s"])
        row["pose_ok"] = bool(np.allclose(sidecar.get("position"), view["position"], atol=POSE_ATOL) and np.allclose(sidecar.get("look_at"), view["look_at"], atol=POSE_ATOL) and np.isclose(float(sidecar.get("focal_length_mm", np.nan)), view["focal_length_mm"]))
        row["meters_per_scene_unit"] = float(sidecar["camera_params"]["metersPerSceneUnit"])
        row["lighting_ok"] = sidecar["variant"] == view["variant"]
        rgb = xp.asarray(loaded["arrays"]["rgb"])
        depth = xp.asarray(loaded["arrays"]["distance_to_camera"])
        semantic = xp.asarray(loaded["arrays"]["semantic_segmentation"])
        instance = xp.asarray(loaded["arrays"]["instance_segmentation"])
        labels = (loaded["labels"] or {}).get("annotators") or {}
        background_ids = [int(i) for i, entry in labels["semantic_segmentation"]["idToLabels"].items() if entry.get("class", "") in ("BACKGROUND", "UNLABELLED")]
        inspector_ids = [int(i) for i, path in labels["instance_segmentation"]["idToLabels"].items() if str(path).startswith(INSPECTOR_ROOT)]
        luma = (rgb[..., :3].astype(xp.float32) / 255.0) @ LUMA_WEIGHTS
        subject = ~xp.isin(semantic, xp.asarray(background_ids)) & xp.isfinite(depth) & (depth > 0)
        inspector = xp.isin(instance, xp.asarray(inspector_ids)) if inspector_ids else xp.zeros(instance.shape, dtype=bool)
        subject_px = int(subject.sum())
        row["rgb_nonzero"] = bool(rgb[..., :3].any())
        row["rgb_finite"] = bool(xp.isfinite(luma).all())
        row["subject_fraction"] = subject_px / subject.size
        row["subject_median"] = float(xp.median(luma[subject])) if subject_px else float("nan")
        row["dark_fraction"] = float((luma[subject] < DARK_LEVEL).mean()) if subject_px else float("nan")
        row["lit_fraction"] = float((luma[subject] >= DARK_LEVEL).mean()) if subject_px else float("nan")
        row["clipped_fraction"] = float(sidecar["rgb_stats"].get("clipped_fraction", np.nan))
        row["classes"] = len(sidecar["semantic"]["classes_present"])
        row["unlabelled_fraction"] = float(sidecar["semantic"]["unlabelled_fraction"])
        row["inspector_fraction"] = float(inspector.mean())
        # a frame with no colour at all was not rendered; a dark frame still carries its geometry and labels
        if not row["rgb_nonzero"]:
            row["disposition"], row["reason"] = "failed", "colour buffer all zero: not rendered"
        elif row["sidecar_missing_fields"] or row["buffers_missing"] or not row["buffer_shapes_ok"] or not row["rgb_finite"]:
            row["disposition"], row["reason"] = "failed", "sidecar or buffer incomplete"
        elif row["renderer"] != "PathTracing" or row["effective_spp"] != row["requested_spp"] or row["requested_spp"] != TOTAL_SPP:
            row["disposition"], row["reason"] = "failed", "renderer or sample count differs from the declared contract"
        elif not subject_px:
            row["disposition"], row["reason"] = "failed", "no labelled surface in frame"
        elif row["lit_fraction"] < LIT_MIN_FRACTION:
            row["disposition"], row["reason"] = "accepted_dark", "rendered and physically dark: geometry and labels present, lit share below the floor"
        else:
            row["disposition"], row["reason"] = "accepted", "rendered with lit and labelled surface"
        LUMA[(name, row["view"])] = luma
        INSPECTOR_MASK[(name, row["view"])] = inspector
        THUMBNAILS[(name, row["view"])] = cp.asnumpy(rgb[::THUMBNAIL_STRIDE, ::THUMBNAIL_STRIDE, :3])
        view_rows.append(row)
    stage.step(launch=name, views=sum(1 for r in view_rows if r["launch"] == name), failed=sum(1 for r in view_rows if r["launch"] == name and r["disposition"] == "failed"))
VIEW_RESULTS = pd.DataFrame(view_rows)
VIEW_RESULTS_PATH = RUN.write_text(RUN.dir("tables") / "view_quality.csv", VIEW_RESULTS.to_csv(index=False), role="table")
display(VIEW_RESULTS.groupby(["launch", "disposition"], as_index=False).agg(views=("view", "count"), subject_fraction_min=("subject_fraction", "min"), dark_fraction_max=("dark_fraction", "max"), lit_fraction_min=("lit_fraction", "min"), inspector_fraction_max=("inspector_fraction", "max"), render_s_median=("render_s", "median")))
stage.done("MEASURED", frames=len(VIEW_RESULTS), dispositions=VIEW_RESULTS["disposition"].value_counts().to_dict(), table=VIEW_RESULTS_PATH.name)

# %% [markdown]
# ### 6.2 Sunlit & Shadowed Regions
#
# The card asks for sunlit and shadowed regions in the set. Each launch reports the share of labelled surface that is lit and the share that is dark across its views.

# %%
# summarise lit and dark surface per launch
REGIONS = VIEW_RESULTS[VIEW_RESULTS["disposition"] != "failed"].groupby("launch", as_index=False).agg(views=("view", "count"), lit_fraction_mean=("lit_fraction", "mean"), dark_fraction_mean=("dark_fraction", "mean"), dark_fraction_max=("dark_fraction", "max"), views_with_dark=("dark_fraction", lambda s: int((s > 0).sum())), views_with_lit=("lit_fraction", lambda s: int((s >= LIT_MIN_FRACTION).sum())))
REGIONS["sunlit_and_shadowed"] = (REGIONS["views_with_dark"] > 0) & (REGIONS["views_with_lit"] > 0)
RUN.write_text(RUN.dir("tables") / "lit_and_dark_regions.csv", REGIONS.to_csv(index=False), role="table")
display(REGIONS)
print(f"[REGIONS] launches={len(REGIONS)} with_both={int(REGIONS['sunlit_and_shadowed'].sum())} dark_level={DARK_LEVEL:.5f} lit_floor={LIT_MIN_FRACTION}")

# %% [markdown]
# ### 6.3 Contact Sheets
#
# One sheet per launch shows every rendered view at reduced size, so a reviewer sees the set the tables describe.

# %%
# draw one contact sheet per launch
SAMPLER.set_phase("figures")
SHEETS = {}
stage = report.start("CONTACT SHEETS", launches=len(LAUNCHES))
for name, spec in report.track(stage, list(LAUNCHES.items()), total=len(LAUNCHES)):
    names = [v["name"].split("__", 1)[1] for v in VIEWS[spec["target"]][spec["preset"]]]
    columns = min(4, len(names))
    rows_n = int(np.ceil(len(names) / columns))
    fig, axes = plt.subplots(rows_n, columns, figsize=(4.2 * columns, 2.6 * rows_n), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, view_name in zip(axes.ravel(), names, strict=False):
        ax.imshow(THUMBNAILS[(name, view_name)])
        ax.set_title(view_name, fontsize=8)
    fig.suptitle(f"{spec['target']} {spec['scenario'] or 'release'} under {spec['preset']} ({spec['role']})", fontsize=10)
    fig.tight_layout()
    SHEETS[name] = figures.publish(fig, RUN.dir("figures") / f"sheet_{name}.png", subject=f"every declared view of launch {name}", sidecar={"launch": name, **spec, "views": VIEW_RESULTS[VIEW_RESULTS["launch"] == name].to_dict(orient="records")}, dpi=FIGURE_DPI)
    stage.step(launch=name, figure=SHEETS[name].name)
stage.done("MEASURED", sheets=len(SHEETS))

# %% [markdown]
# ## 7. Comparisons
#
# ### 7.1 Device Metrics
#
# Mean absolute luma difference and structural similarity are computed on the device, with a host cross-check on one pair.

# %%
# define the device image metrics and cross-check them against the host implementation
SAMPLER.set_phase("comparisons")


def device_ssim(a: object, b: object, sigma: float = 1.5, truncate: float = 3.5, k1: float = 0.01, k2: float = 0.03) -> float:
    """Structural similarity on luma with the same Gaussian window as the host implementation."""
    filt = lambda x: cp_ndimage.gaussian_filter(x, sigma=sigma, truncate=truncate, mode="reflect")  # noqa: E731
    c1, c2 = k1**2, k2**2
    mu_a, mu_b = filt(a), filt(b)
    var_a, var_b, cov = filt(a * a) - mu_a * mu_a, filt(b * b) - mu_b * mu_b, filt(a * b) - mu_a * mu_b
    return float((((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2))).mean())


def shipped_luma(target: str, preset: str, view_name: str) -> object:
    """The luma of the frame a release ships for one declared view, on the device."""
    rgb = xp.asarray(np.load(RELEASES[target]["views_dir"] / preset / f"{view_name}__rgb.npy", allow_pickle=False))
    return (rgb[..., :3].astype(xp.float32) / 255.0) @ LUMA_WEIGHTS


first_launch = REPEAT_OF
first_view = VIEWS[repeat_target][SCENARIO_PRESET][0]["name"].split("__", 1)[1]
host_a = np.asarray(renders.load_view(RESULTS[first_launch].out_dir, f"{SCENARIO_PRESET}__{first_view}")["arrays"]["rgb"])
host_b = np.load(RELEASES[repeat_target]["views_dir"] / SCENARIO_PRESET / f"{first_view}__rgb.npy", allow_pickle=False)
device_a, device_b = LUMA[(first_launch, first_view)], shipped_luma(repeat_target, SCENARIO_PRESET, first_view)
CROSS_CHECK = {"launch": first_launch, "view": first_view, "device_mad": float(xp.abs(device_a - device_b).mean()), "host_mad": imagecompare.mad(host_a, host_b), "device_ssim": device_ssim(device_a, device_b), "host_ssim": imagecompare.ssim(host_a, host_b)}
display(pd.DataFrame([CROSS_CHECK]))
print(f"[METRICS cross-check] {CROSS_CHECK}")

# %% [markdown]
# ### 7.2 Repeat Floor
#
# The second launch of one combination under the scenario preset gives each view's repeat difference in this run. Scenario differences are read against it.

# %%
# measure the repeat difference of every view
repeat_rows = []
for view in VIEWS[repeat_target][SCENARIO_PRESET]:
    view_name = view["name"].split("__", 1)[1]
    a, b = LUMA[(REPEAT_OF, view_name)], LUMA[(f"{REPEAT_OF}__repeat", view_name)]
    repeat_rows.append({"view": view_name, "repeat_mad": float(xp.abs(a - b).mean()), "repeat_ssim": device_ssim(a, b), "repeat_changed_fraction": float((xp.abs(a - b) >= DARK_LEVEL).mean()), "repeat_changed_pixels": int((xp.abs(a - b) >= DARK_LEVEL).sum())})
REPEAT = pd.DataFrame(repeat_rows)
REPEAT_PATH = RUN.write_text(RUN.dir("tables") / "repeat_floor.csv", REPEAT.to_csv(index=False), role="table")
display(REPEAT)
print(f"[REPEAT] views={len(REPEAT)} mad_max={REPEAT['repeat_mad'].max():.3e} mad_median={REPEAT['repeat_mad'].median():.3e} ssim_min={REPEAT['repeat_ssim'].min():.6f} identical_views={int((REPEAT['repeat_mad'] == 0).sum())} table={REPEAT_PATH.name}")

# %% [markdown]
# ### 7.3 Mission Root, Release Root & Shipped Frames
#
# The combinations without a damage scenario render the same target the release rendered, with the inspector added to the scene. Each of their views is compared with the frame the release ships. Under the scenario preset the release root itself is also rendered in this job, so the difference splits into what the mission root adds (mission against release root, same job) and what changed since the release shipped (release root against the shipped frame). One combination is also rendered with the inspector deactivated and with only its lights deactivated, which attributes what the mission root adds. No frozen tolerance exists for these releases, so the differences are measured and reported, not judged.

# %%
# compare the undamaged combinations with the release root rendered here and with the frames each release ships
def pair_metrics(a: object, b: object, outside: object) -> dict:
    """Mean absolute luma difference, structural similarity and changed-pixel share of one pair of views."""
    diff = xp.abs(a - b)
    return {"mad": float(diff.mean()), "ssim": device_ssim(a, b), "mad_outside_inspector": float(diff[outside].mean()), "changed_fraction": float((diff >= DARK_LEVEL).mean())}


shipped_rows = []
BASELINE_LAUNCHES = {name: spec for name, spec in LAUNCHES.items() if spec["role"] == "set" and spec["scenario"] in ("", BASELINE_SCENARIO)}
stage = report.start("SHIPPED COMPARISON", launches=len(BASELINE_LAUNCHES))
for name, spec in report.track(stage, list(BASELINE_LAUNCHES.items()), total=len(BASELINE_LAUNCHES)):
    control = f"{spec['target']}__release_root__{spec['preset']}__control"
    for view in VIEWS[spec["target"]][spec["preset"]]:
        view_name = view["name"].split("__", 1)[1]
        mine, shipped = LUMA[(name, view_name)], shipped_luma(spec["target"], spec["preset"], view_name)
        outside = ~INSPECTOR_MASK[(name, view_name)]
        shipped_rows.append({"launch": name, "target": spec["target"], "preset": spec["preset"], "view": view_name, "pair": "mission_vs_shipped", "inspector_fraction": float((~outside).mean()), **pair_metrics(mine, shipped, outside)})
        if control in LAUNCHES:
            here = LUMA[(control, view_name)]
            shipped_rows.append({"launch": name, "target": spec["target"], "preset": spec["preset"], "view": view_name, "pair": "mission_vs_release_root", "inspector_fraction": float((~outside).mean()), **pair_metrics(mine, here, outside)})
            shipped_rows.append({"launch": control, "target": spec["target"], "preset": spec["preset"], "view": view_name, "pair": "release_root_vs_shipped", "inspector_fraction": 0.0, **pair_metrics(here, shipped, xp.ones(here.shape, dtype=bool))})
        for ablation in ("no_inspector", "no_inspector_lights"):
            ablated = f"{name}__{ablation}"
            if ablated in LAUNCHES:
                shipped_rows.append({"launch": name, "target": spec["target"], "preset": spec["preset"], "view": view_name, "pair": f"mission_vs_{ablation}", "inspector_fraction": float((~outside).mean()), **pair_metrics(mine, LUMA[(ablated, view_name)], outside)})
                if control in LAUNCHES:
                    shipped_rows.append({"launch": ablated, "target": spec["target"], "preset": spec["preset"], "view": view_name, "pair": f"{ablation}_vs_release_root", "inspector_fraction": 0.0, **pair_metrics(LUMA[(ablated, view_name)], LUMA[(control, view_name)], xp.ones(mine.shape, dtype=bool))})
    stage.step(launch=name, views=len(VIEWS[spec["target"]][spec["preset"]]), control=control in LAUNCHES)
SHIPPED = pd.DataFrame(shipped_rows)
SHIPPED_PATH = RUN.write_text(RUN.dir("tables") / "against_shipped_frames.csv", SHIPPED.to_csv(index=False), role="table")
display(SHIPPED.groupby(["pair", "target", "preset"], as_index=False).agg(views=("view", "count"), identical=("mad", lambda s: int((s == 0).sum())), mad_median=("mad", "median"), mad_max=("mad", "max"), changed_fraction_max=("changed_fraction", "max"), ssim_min=("ssim", "min"), inspector_views=("inspector_fraction", lambda s: int((s > 0).sum()))))
stage.done("MEASURED", rows=len(SHIPPED), pairs=",".join(sorted(SHIPPED["pair"].unique())), table=SHIPPED_PATH.name)

# %% [markdown]
# ### 7.4 Scenario Differences
#
# Each damage scenario is compared view by view with the undamaged combination of its target under the same preset, on two readings against that view's repeat: the mean difference over the frame, and the count of pixels whose luma changes by at least one quantum, which a small local change moves where the mean does not. A view counts as showing the scenario when either reaches the detection ratio over the repeat.

# %%
# compare every damage scenario with the undamaged combination of its target
scenario_rows = []
SCENARIO_LAUNCHES = {name: spec for name, spec in LAUNCHES.items() if spec["role"] == "set" and spec["scenario"] not in ("", BASELINE_SCENARIO)}
stage = report.start("SCENARIO DIFFERENCES", launches=len(SCENARIO_LAUNCHES), detect_ratio=DETECT_RATIO)
for name, spec in report.track(stage, list(SCENARIO_LAUNCHES.items()), total=len(SCENARIO_LAUNCHES)):
    baseline = f"{spec['target']}__{BASELINE_SCENARIO}__{spec['preset']}"
    if baseline not in LAUNCHES:
        raise RuntimeError(f"scenario launch {name} has no undamaged launch {baseline} to compare with")
    for view in VIEWS[spec["target"]][spec["preset"]]:
        view_name = view["name"].split("__", 1)[1]
        diff = xp.abs(LUMA[(name, view_name)] - LUMA[(baseline, view_name)])
        measured = spec["target"] == repeat_target and view_name in set(REPEAT["view"])
        floor = float(REPEAT.loc[REPEAT["view"] == view_name, "repeat_mad"].iloc[0]) if measured else float("nan")
        floor_pixels = int(REPEAT.loc[REPEAT["view"] == view_name, "repeat_changed_pixels"].iloc[0]) if measured else -1
        mad = float(diff.mean())
        changed = int((diff >= DARK_LEVEL).sum())
        # an identical repeat gives the mean no floor to scale, so the pixel reading alone decides that view
        detected_mad = bool(floor > 0 and mad >= DETECT_RATIO * floor) if measured else None
        detected_pixels = bool(changed > 0 and changed >= DETECT_RATIO * max(floor_pixels, 1)) if measured else None
        scenario_rows.append({"launch": name, "scenario": spec["scenario"], "preset": spec["preset"], "view": view_name, "mad": mad, "ssim": device_ssim(LUMA[(name, view_name)], LUMA[(baseline, view_name)]), "changed_fraction": changed / diff.size, "changed_pixels": changed, "repeat_mad": floor, "repeat_changed_pixels": floor_pixels, "detected_mad": detected_mad, "detected_pixels": detected_pixels, "detected": (detected_mad or detected_pixels) if measured else None})
    stage.step(launch=name, views_detected=sum(1 for r in scenario_rows if r["launch"] == name and r["detected"]))
SCENARIO_DIFF = pd.DataFrame(scenario_rows)
SCENARIO_PATH = RUN.write_text(RUN.dir("tables") / "scenario_differences.csv", SCENARIO_DIFF.to_csv(index=False), role="table")
SCENARIO_SUMMARY = SCENARIO_DIFF.groupby("scenario", as_index=False).agg(views=("view", "count"), views_detected=("detected", lambda s: int(s.fillna(False).sum())), views_detected_pixels=("detected_pixels", lambda s: int(s.fillna(False).sum())), mad_max=("mad", "max"), changed_pixels_max=("changed_pixels", "max"), ssim_min=("ssim", "min")) if len(SCENARIO_DIFF) else pd.DataFrame()
display(SCENARIO_SUMMARY)
stage.done("MEASURED", rows=len(SCENARIO_DIFF), table=SCENARIO_PATH.name)

# %% [markdown]
# ### 7.5 Scenario Figure
#
# The share of each view's pixels that a scenario changes, per scenario, beside the repeat's share for the same views.

# %%
# draw the changed-pixel share of every scenario view against the repeat
print(f"[FIGURE before] scenario rows={len(SCENARIO_DIFF)} repeat views={len(REPEAT)} threshold={DARK_LEVEL:.5f}")
fig, ax = plt.subplots(figsize=(13, 5))
if len(SCENARIO_DIFF):
    pivot = SCENARIO_DIFF.pivot(index="view", columns="scenario", values="changed_fraction")
    pivot["repeat"] = REPEAT.set_index("view")["repeat_changed_fraction"]
    pivot.plot(kind="bar", ax=ax, width=0.85)
    ax.set_yscale("symlog", linthresh=1e-6)
ax.set(title="share of pixels changed against the undamaged combination, per view", xlabel="declared view", ylabel="changed pixel share")
ax.legend(fontsize=7)
fig.tight_layout()
FIGURE_SCENARIO = figures.publish(fig, RUN.dir("figures") / "scenario_changed_share.png", subject="changed pixel share of every scenario view against the undamaged combination, with the repeat's share", sidecar={"scenario_differences": SCENARIO_DIFF.to_dict(orient="records"), "repeat": REPEAT.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE_SCENARIO}")

# %% [markdown]
# ## 8. Throughput
#
# Seconds per delivered frame, renderer seconds per frame, Kit start time and peak process memory per launch, from each launch's capture report, and valid frames per hour for the whole capture phase at the configured owner count.

# %%
# read throughput and memory per launch from the capture reports
throughput_rows = []
stage = report.start("THROUGHPUT", launches=len(RESULTS), workers=CAPTURE_WORKERS)
for name, result in report.track(stage, list(RESULTS.items()), total=len(RESULTS)):
    payload = result.report
    frames = VIEW_RESULTS[(VIEW_RESULTS["launch"] == name) & (VIEW_RESULTS["disposition"] != "failed")]
    memory = payload.get("memory_peak") or {}
    throughput_rows.append({"launch": name, "status": result.status, "frames_valid": len(frames), "launch_elapsed_s": float(payload.get("elapsed_s", np.nan)), "kit_startup_s": float((payload.get("kit") or {}).get("startup_s", np.nan)), "view_total_s_median": float(frames["view_total_s"].median()), "render_s_median": float(frames["render_s"].median()), "peak_process_mib": float(memory.get("peak_process_mib") or np.nan), "peak_device_used_mib": float(memory.get("peak_device_used_mib") or np.nan)})
THROUGHPUT = pd.DataFrame(throughput_rows)
VALID_FRAMES = int((VIEW_RESULTS["disposition"] != "failed").sum())
FRESH = THROUGHPUT[THROUGHPUT["status"] == "MEASURED"]
THROUGHPUT_SUMMARY = {"workers": CAPTURE_WORKERS, "launches": len(THROUGHPUT), "launches_rendered_this_job": len(FRESH), "valid_frames": VALID_FRAMES, "capture_elapsed_s": round(CAPTURE_ELAPSED_S, 1), "valid_frames_per_hour_this_job": (float(FRESH["frames_valid"].sum()) / CAPTURE_ELAPSED_S * 3600.0) if len(FRESH) == len(THROUGHPUT) else None, "launch_elapsed_s_median": float(THROUGHPUT["launch_elapsed_s"].median()), "peak_process_mib_max": float(THROUGHPUT["peak_process_mib"].max()), "required_mib": REQUIRED_MIB, "device_uuid": GRANTED.device_uuids[0], "job_id": GRANTED.job_id}
THROUGHPUT_PATH = RUN.write_text(RUN.dir("tables") / "throughput.csv", THROUGHPUT.to_csv(index=False), role="table")
RUN.write_json(RUN.dir("reports") / "throughput_summary.json", THROUGHPUT_SUMMARY, role="report")
display(THROUGHPUT)
stage.done("MEASURED", table=THROUGHPUT_PATH.name, **{k: v for k, v in THROUGHPUT_SUMMARY.items() if k not in ("device_uuid", "job_id")})

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance
#
# The G1-14 criteria for this set, each scored from a table written above.

# %%
# record the acceptance criteria
SAMPLER.set_phase("acceptance")
SET_VIEWS = VIEW_RESULTS[VIEW_RESULTS["role"] == "set"]
PER_COMBINATION = SET_VIEWS.groupby(["target", "scenario"]).agg(views=("view", "nunique"), width=("width", "min"), height=("height", "min"))
SIDECARS_OK = bool(VIEW_RESULTS["sidecar_present"].all()) and bool((VIEW_RESULTS["sidecar_missing_fields"].fillna("") == "").all())
BUFFERS_OK = bool((VIEW_RESULTS["buffers_missing"].fillna("") == "").all()) and bool(VIEW_RESULTS["buffer_shapes_ok"].fillna(False).all())
UNRENDERED = VIEW_RESULTS[VIEW_RESULTS["disposition"] == "failed"]
ACCEPT.record("MV-01", "The published root matches its recorded digest, the package records every combination as passed, and every session root restates the root's units and carries the inspector", passed=IDENTITY["root_sha256"] == IDENTITY["root_sha256_recorded"] and bool(PACKAGE_CHECKS["passed"].all()) and len(STAGES) == len(COMBINATIONS), measured=f"combinations={len(COMBINATIONS)} session_roots={len(STAGES)} ablation_roots={len(ABLATION_STAGES)} root_sha_matches={IDENTITY['root_sha256'] == IDENTITY['root_sha256_recorded']}", evidence="tables/launch_plan.csv")
ACCEPT.record("MV-02", "Every combination has at least the declared number of views at or above the declared frame, rendered under path tracing at the declared samples", passed=len(PER_COMBINATION) == len(COMBINATIONS) and bool((PER_COMBINATION["views"] >= MIN_VIEWS).all()) and bool((PER_COMBINATION["width"] >= MIN_WIDTH).all()) and bool((PER_COMBINATION["height"] >= MIN_HEIGHT).all()) and bool((VIEW_RESULTS["renderer"] == "PathTracing").all()) and bool((VIEW_RESULTS["effective_spp"] == TOTAL_SPP).all()), measured=f"combinations={len(PER_COMBINATION)}/{len(COMBINATIONS)} views_min={int(PER_COMBINATION['views'].min())} floor={MIN_VIEWS} frame_min={int(PER_COMBINATION['width'].min())}x{int(PER_COMBINATION['height'].min())} spp={sorted(VIEW_RESULTS['effective_spp'].dropna().astype(int).unique().tolist())}", evidence="tables/view_quality.csv")
ACCEPT.record("MV-03", "No sidecar is missing, every sidecar carries renderer, samples, timing, device memory and exposure, and every requested buffer is present at full size", passed=SIDECARS_OK and BUFFERS_OK, measured=f"frames={len(VIEW_RESULTS)} sidecars_present={int(VIEW_RESULTS['sidecar_present'].sum())} sidecars_complete={SIDECARS_OK} buffers_complete={BUFFERS_OK}", evidence="tables/view_quality.csv")
ACCEPT.record("MV-04", "Every frame is rendered: none has an all-zero colour buffer, and every dark frame carries its geometry and labels and is recorded as physically dark", passed=len(UNRENDERED) == 0 and bool(VIEW_RESULTS["rgb_nonzero"].fillna(False).all()), measured=f"dispositions={VIEW_RESULTS['disposition'].value_counts().to_dict()} failed={len(UNRENDERED)}", evidence="tables/view_quality.csv")
ACCEPT.record("MV-05", "Every frame is rendered with its declared camera and lighting preset in the published root's metres per scene unit", passed=bool(VIEW_RESULTS["pose_ok"].fillna(False).all()) and bool(VIEW_RESULTS["lighting_ok"].fillna(False).all()) and bool(np.isclose(VIEW_RESULTS["meters_per_scene_unit"], ROOT_METERS_PER_UNIT, rtol=UNIT_RTOL).all()), measured=f"pose_ok={int(VIEW_RESULTS['pose_ok'].sum())}/{len(VIEW_RESULTS)} lighting_ok={int(VIEW_RESULTS['lighting_ok'].sum())}/{len(VIEW_RESULTS)} units={sorted(VIEW_RESULTS['meters_per_scene_unit'].dropna().unique().tolist())} root={ROOT_METERS_PER_UNIT}", evidence="tables/view_quality.csv")
ACCEPT.record("MV-06", "Every launch shows lit and dark labelled surface, the repeat floor is measured on every view, and every scenario view is read against it", passed=bool(REGIONS["sunlit_and_shadowed"].all()) and len(REPEAT) == len(VIEWS[repeat_target][SCENARIO_PRESET]) and (len(SCENARIO_DIFF) == 0 or bool(SCENARIO_DIFF["detected"].notna().all())), measured=f"launches_with_both={int(REGIONS['sunlit_and_shadowed'].sum())}/{len(REGIONS)} repeat_views={len(REPEAT)} repeat_mad_max={REPEAT['repeat_mad'].max():.3e} scenario_rows={len(SCENARIO_DIFF)}", evidence="tables/lit_and_dark_regions.csv")
FRESH_STARTS = LAUNCH_TABLE[LAUNCH_TABLE["status"] == "MEASURED"]
ACCEPT.record("MV-07", "Every launch rendered in this run started normally, its shader warm-up and stage load each within the ceiling, so no frame comes from a cold start", passed=bool(FRESH_STARTS["normal_start"].fillna(False).all()), measured=f"measured={len(FRESH_STARTS)} abnormal={int((~FRESH_STARTS['normal_start'].fillna(False)).sum())} relaunched={len(RELAUNCHED)} shader_warmup_s_max={FRESH_STARTS['shader_warmup_s'].max()} stage_load_s_max={FRESH_STARTS['stage_load_s'].max()} ceiling_s={MAX_WARMUP_S}", evidence="tables/launches.csv")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} path={ACCEPTANCE_PATH}")

# %% [markdown]
# ### 9.2 Compute
#
# Compute across the phases, from the sampler.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.parquet")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase", sidecar={"phases": PHASES.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 9.3 Close-Out
#
# The headline numbers and the artifact paths a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "package": str(PACKAGE), "manifest_sha256": IDENTITY["manifest_sha256"], "releases": {t: str(r["folder"]) for t, r in RELEASES.items()}, "combinations": len(COMBINATIONS), "launches": len(LAUNCH_TABLE),
           "frames": len(VIEW_RESULTS), "set_frames": len(SET_VIEWS), "dispositions": VIEW_RESULTS["disposition"].value_counts().to_dict(), "repeat_mad_max": float(REPEAT["repeat_mad"].max()), "throughput": THROUGHPUT_SUMMARY, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "device_uuid": GRANTED.device_uuids[0], "cache": str(CACHE.root), "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} frames={SUMMARY['frames']} launches={SUMMARY['launches']} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH} cache={CACHE.root}")
