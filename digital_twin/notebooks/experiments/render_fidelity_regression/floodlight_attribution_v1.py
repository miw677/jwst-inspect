# %% [markdown]
# # Floodlight Attribution V1
#
# Render fidelity and regression study, experiment `floodlight_attribution_v1`, task cards G1-14 and G1-08. The mission scene validation run of record (job 14800) found that the inspector's four floodlights change a median 17.7 percent of healthy JWST pixels, mostly darker, although added light can only brighten a physical scene. This run renders the same declared views with the inspector's lights on and off under the path tracer's default settings and under each setting that can lose or redistribute energy: the firefly filter, many-light sampling and the denoiser. The setting under which the darkening disappears names the mechanism. Protocol `research/studies/render_fidelity_regression/protocols/floodlight_attribution_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Package, Views & Stages](#3-package-views--stages)
# - [4. Rendering](#4-rendering)
# - [5. Readback](#5-readback)
# - [6. Attribution](#6-attribution)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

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
from pxr import Sdf, Usd, UsdGeom, UsdLux  # session roots and the inspector's lights

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, perf, renders, renderstage, report, run, telemetry  # harness

try:
    import cupy as cp  # device arrays for per-pixel statistics
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "floodlight_attribution_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The launches run as container steps inside this allocation and the per-pixel work runs on the same granted device.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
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
# Every input and tunable, frozen before anything renders. The setting arms are a knob, so another candidate setting is a configuration change.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
PACKAGE = Path(K("FA_PACKAGE", "/data/shared/assets/digital_twin/mission_scene/versions/v3"))
RELEASE_ROOT_PATTERN = re.compile(K("FA_RELEASE_ROOT_PATTERN", r"_inspect_scene_v[0-9_]+\.usda$"))
TARGET = K("FA_TARGET", "jwst")
SCENARIO = K("FA_SCENARIO", "healthy")
PRESET = K("FA_PRESET", "mirror_specular")
ARM_SETTINGS = json.loads(K("FA_ARM_SETTINGS", '{"reference": {}}'))
DENOISER_KNOB = K("FA_DENOISER_KNOB", "RENDER_DENOISER")
VIEW_NAMES = K("FA_VIEW_NAMES", "", config.as_str_list, test=K("FA_VIEW_NAMES_TEST", "mirror_face_on", config.as_str_list))
WIDTH = K("FA_WIDTH", 1920, int, units="px")
HEIGHT = K("FA_HEIGHT", 1080, int, units="px")
TOTAL_SPP = K("FA_TOTAL_SPP", 128, int, units="samples")
SPP_KNOB = K("FA_SPP_KNOB", "TOTAL_SPP", note="the arm key that sets an arm's own sample count")
SPP_PER_ITERATION = K("FA_SPP_PER_ITERATION", 128, int, units="samples", note="the Kit per-iteration count; an arm above it accumulates with --accumulate-total")
HDR_ANNOTATOR = K("FA_HDR_ANNOTATOR", "HdrColor", note="the unclipped colour buffer read beside the eight-bit rgb when the annotators include it")
VARIANT_PRIM = K("FA_VARIANT_PRIM", "/World/Environment")
VARIANT_SET = K("FA_VARIANT_SET", "lighting")
INSPECTOR_ROOT = K("FA_INSPECTOR_ROOT", "/World/Inspector")
ANNOTATORS = K("FA_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
CAPTURE_WORKERS = K("FA_CAPTURE_WORKERS", 1, int, units="workers")
REQUIRED_MIB = K("FA_REQUIRED_MIB", 8400, int, units="MiB")
CAPTURE_TIMEOUT_S = K("FA_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
CACHE_ENABLED = K("FA_CACHE_ENABLED", True, config.as_bool)
CACHE_FAMILY = K("FA_CACHE_FAMILY", "floodlight_attribution")
MAX_WARMUP_S = K("FA_MAX_WARMUP_S", 60.0, float, units="s")
DEGRADED_RELAUNCHES = K("FA_DEGRADED_RELAUNCHES", 1, int, units="relaunches")
QUANTA = K("FA_QUANTA", 1.0, float, units="quanta")
POSE_ATOL = K("FA_POSE_ATOL", 1e-6, float, units="scene units")
FIGURE_DPI = K("FA_FIGURE_DPI", 150, int, units="dpi")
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
print(f"[PARAMS arms] {json.dumps(ARM_SETTINGS)} denoiser_knob={DENOISER_KNOB} quanta={QUANTA} max_warmup_s={MAX_WARMUP_S}")
print(f"[PARAMS] mode={RUN_MODE} package={PACKAGE} target={TARGET} scenario={SCENARIO} preset={PRESET} views={VIEW_NAMES or 'all declared'} {WIDTH}x{HEIGHT} spp={TOTAL_SPP} workers={CAPTURE_WORKERS} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")

# %% [markdown]
# ## 3. Package, Views & Stages
#
# ### 3.1 Package & Release
#
# The run reads the pinned mission scene, checks its root against the recorded digest, and finds the release the target variant composes.

# %%
# read the package and the composed release
SAMPLER.set_phase("package")
print(f"[PACKAGE before] package={PACKAGE} target={TARGET} scenario={SCENARIO} pattern={RELEASE_ROOT_PATTERN.pattern}")
CHECKS = json.loads((PACKAGE / "CHECKS.json").read_text(encoding="utf-8"))
ROOT = PACKAGE / CHECKS["root"]
ROOT_SHA = hashlib.sha256(ROOT.read_bytes()).hexdigest()
composed = Usd.Stage.Open(str(ROOT), Usd.Stage.LoadAll)
with Usd.EditContext(composed, composed.GetSessionLayer()):
    composed.GetPrimAtPath("/World").GetVariantSets().GetVariantSet("target").SetVariantSelection(TARGET)
roots = sorted({layer.realPath for layer in composed.GetUsedLayers() if layer.realPath and RELEASE_ROOT_PATTERN.search(Path(layer.realPath).name)})
if len(roots) != 1:
    raise RuntimeError(f"target {TARGET} composes {len(roots)} release roots: {roots}")
RELEASE_DIR = Path(roots[0]).parent
ROOT_METERS_PER_UNIT = UsdGeom.GetStageMetersPerUnit(composed)
ROOT_UP_AXIS = UsdGeom.GetStageUpAxis(composed)
print(f"[PACKAGE] root={ROOT} sha_matches={CHECKS['root_sha256'] == ROOT_SHA} release={RELEASE_DIR} meters_per_unit={ROOT_METERS_PER_UNIT} up={ROOT_UP_AXIS}")
if CHECKS["root_sha256"] != ROOT_SHA:
    raise RuntimeError(f"published root digest {ROOT_SHA[:16]} differs from the recorded {CHECKS['root_sha256'][:16]}")

# %% [markdown]
# ### 3.2 Declared Views
#
# The release's declared views for the preset, with pose, lens and calibrated exposure from its capture report.

# %%
# read the declared views of the preset
capture_report = renders.read_capture_report(RELEASE_DIR / "validation_renders" / PRESET / "capture_report.json")
CALIBRATION_VIEW = f"{PRESET}__{capture_report['exposure']['calibration_view']}"
VIEWS = []
stage = report.start("VIEWS", preset=PRESET, captures=len(capture_report["captures"]), names=",".join(VIEW_NAMES) or "all")
for capture in report.track(stage, capture_report["captures"], total=len(capture_report["captures"])):
    if VIEW_NAMES and capture["view"] not in VIEW_NAMES and capture["view"] != capture_report["exposure"]["calibration_view"]:
        continue
    view = {"name": f"{PRESET}__{capture['view']}", "position": capture["position"], "look_at": capture["look_at"], "exposure_time_s": float(capture["exposure"]["exposure_time_s"]), "focal_length_mm": float(capture["focal_length_mm"]), "horizontal_aperture_mm": float(capture["horizontal_aperture_mm"]), "variant": {"set": VARIANT_SET, "selection": PRESET}}
    if capture.get("up"):
        view["up"] = capture["up"]
    VIEWS.append(view)
display(pd.DataFrame([{"view": v["name"], "exposure_time_s": v["exposure_time_s"], "focal_length_mm": v["focal_length_mm"]} for v in VIEWS]))
stage.done("MEASURED", views=len(VIEWS), calibration=CALIBRATION_VIEW)

# %% [markdown]
# ### 3.3 Session Roots
#
# Two session roots over the published root select the target and scenario: one as published, and one with every light under the inspector deactivated. Each is reopened and checked.

# %%
# write the lights-on and lights-off session roots and verify their light state
def session_root(lights_on: bool) -> tuple[Path, list[str]]:
    """A layer over the published root that selects the target and scenario, with the inspector's lights left on or deactivated."""
    path = RUN.dir("stages") / f"{TARGET}__{SCENARIO}__lights_{'on' if lights_on else 'off'}.usda"
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = [str(ROOT)]
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(stage, ROOT_METERS_PER_UNIT)
    UsdGeom.SetStageUpAxis(stage, ROOT_UP_AXIS)
    world = stage.GetPrimAtPath("/World")
    stage.SetDefaultPrim(world)
    world.GetVariantSets().GetVariantSet("target").SetVariantSelection(TARGET)
    world.GetVariantSets().GetVariantSet("scenario").SetVariantSelection(SCENARIO)
    lights = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(INSPECTOR_ROOT)) if p.HasAPI(UsdLux.LightAPI)]
    if not lights:
        raise RuntimeError(f"no lights under {INSPECTOR_ROOT}")
    if not lights_on:
        for light in lights:
            stage.OverridePrim(light).SetActive(False)
    layer.Save()
    return path, lights


STAGES, stage_rows = {}, []
stage = report.start("SESSION ROOTS", light_states=2, inspector=INSPECTOR_ROOT)
for lights_on in report.track(stage, [True, False], total=2):
    path, lights = session_root(lights_on)
    reopened = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    active = [p for p in Usd.PrimRange(reopened.GetPrimAtPath(INSPECTOR_ROOT)) if p.HasAPI(UsdLux.LightAPI) and p.IsActive()]
    light_attrs = {name: reopened.GetPrimAtPath(lights[0]).GetAttribute(name).Get() for name in ("inputs:intensity", "inputs:exposure", "inputs:normalize", "inputs:radius", "inputs:shaping:cone:angle", "photometric:power")}
    row = {"lights": "on" if lights_on else "off", "stage": path.name, "lights_authored": len(lights), "lights_active": len(active), "first_light": json.dumps({k: (float(v) if isinstance(v, float) else v) for k, v in light_attrs.items()}, default=str)}
    if (lights_on and len(active) != len(lights)) or (not lights_on and active):
        raise RuntimeError(f"session root {path} does not hold its light state: {row}")
    STAGES[lights_on] = path
    stage_rows.append(row)
    RUN.register(path, role="usd")
display(pd.DataFrame(stage_rows))
stage.done("MEASURED", stages=",".join(r["stage"] for r in stage_rows), lights_authored=stage_rows[0]["lights_authored"])

# %% [markdown]
# ## 4. Rendering
#
# ### 4.1 Launch Plan & Admission
#
# Every setting arm renders the views twice, lights on and lights off; the reference arm renders lights on a second time for this run's repeat. The budget is asserted before the first capture.

# %%
# lay out every launch and assert the grant
LAUNCHES = {}
stage = report.start("LAUNCH PLAN", arms=len(ARM_SETTINGS))
for arm, settings in report.track(stage, list(ARM_SETTINGS.items()), total=len(ARM_SETTINGS)):
    for lights_on in (True, False):
        LAUNCHES[f"{arm}__lights_{'on' if lights_on else 'off'}"] = {"arm": arm, "lights_on": lights_on, "settings": settings, "role": "measure"}
first_arm = next(iter(ARM_SETTINGS))
LAUNCHES[f"{first_arm}__lights_on__repeat"] = {"arm": first_arm, "lights_on": True, "settings": ARM_SETTINGS[first_arm], "role": "repeat"}
PLAN = pd.DataFrame([{"launch": k, "arm": v["arm"], "lights_on": v["lights_on"], "role": v["role"], "settings": json.dumps(v["settings"])} for k, v in LAUNCHES.items()])
display(PLAN)
allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} concurrent capture(s) at {WIDTH}x{HEIGHT}")
stage.done("MEASURED", launches=len(LAUNCHES), frames=len(LAUNCHES) * len(VIEWS), workers=CAPTURE_WORKERS, required_mib=REQUIRED_MIB * CAPTURE_WORKERS, granted_mib=GRANTED.budget_mib)

# %% [markdown]
# ### 4.2 Requests
#
# Each arm's renderer settings are launch settings the capture program reads back after the stage opens; the denoiser arm sets the denoiser knob the Kit contract carries. Each arm keeps its own shader cache family, so an arm whose settings compile different shaders is warmed on its own.

# %%
# build one capture request per launch
def arm_request(name: str, spec: dict) -> dict:
    """The capture request of one launch, with the arm's launch settings and denoiser state."""
    knobs = dict(K.values())
    launch_settings = {path: value for path, value in spec["settings"].items() if path.startswith("/")}
    if DENOISER_KNOB in spec["settings"]:
        knobs[DENOISER_KNOB] = bool(spec["settings"][DENOISER_KNOB])
    spp = int(spec["settings"].get(SPP_KNOB, TOTAL_SPP))
    accumulate = ["--accumulate-total"] if spp > SPP_PER_ITERATION else []
    return {
        "name": f"floodlight_{name}", "stage_path": STAGES[spec["lights_on"]], "views": VIEWS, "out_dir": RUN.dir("renders") / name, "log_path": RUN.dir("logs") / f"capture_{name}.log",
        "width": WIDTH, "height": HEIGHT, "total_spp": spp, "knobs": knobs, "exposure_mode": "fixed", "exposure_time_s": float(VIEWS[0]["exposure_time_s"]), "calibration_view": CALIBRATION_VIEW,
        "annotators": ANNOTATORS, "timeout_s": CAPTURE_TIMEOUT_S, "extra_flags": ["--variant-prim", VARIANT_PRIM, *accumulate], "launch_settings": launch_settings or None, "cache_family": f"{CACHE_FAMILY}_{spec['arm']}",
    }


print(f"[REQUESTS before] launches={len(LAUNCHES)} denoiser_knob={DENOISER_KNOB} cache_family={CACHE_FAMILY}")
REQUESTS = {name: arm_request(name, spec) for name, spec in LAUNCHES.items()}
print(f"[REQUESTS spp] {{n: r['total_spp'] for n, r in REQUESTS.items()}} accumulating={[n for n, r in REQUESTS.items() if '--accumulate-total' in r['extra_flags']]} hdr={HDR_ANNOTATOR in ANNOTATORS.split(',')}")
print(f"[REQUESTS] launches={len(REQUESTS)} families={sorted({r['cache_family'] for r in REQUESTS.values()})} denoiser_by_launch={ {n: r['knobs'][DENOISER_KNOB] for n, r in REQUESTS.items()} }")

# %% [markdown]
# ### 4.3 Lane Warm-Up
#
# One discarded launch per arm and worker lane warms that arm's shader cache, because a cold start moves pixels (D-apmc5-041, D-apmc5-077).

# %%
# warm each arm's shader cache per lane with a discarded launch on the calibration view
SAMPLER.set_phase("warmup")


def start_spans(payload: dict) -> dict[str, float | None]:
    """Seconds one launch spent in its shader warm-up and stage load NVTX ranges."""
    spans = {row["range"]: float(row["total_s"]) for row in (payload.get("nvtx") or [])}
    return {"shader_warmup_s": spans.get("shader_warmup"), "stage_load_s": spans.get("stage_load")}


def normal_start(spans: dict[str, float | None]) -> bool:
    """A launch started normally when both start ranges were recorded and neither exceeded the ceiling."""
    return all(value is not None and value <= MAX_WARMUP_S for value in spans.values())


calibration = [v for v in VIEWS if v["name"] == CALIBRATION_VIEW]
WARMUP_ROWS = []
stage = report.start("LANE WARMUP", arms=len(ARM_SETTINGS), lanes=CAPTURE_WORKERS, max_warmup_s=MAX_WARMUP_S)
for arm in report.track(stage, list(ARM_SETTINGS), total=len(ARM_SETTINGS)):
    base = REQUESTS[f"{arm}__lights_on"]
    warmups = {f"warmup__{arm}__{lane}": {**base, "name": f"floodlight_warmup_{arm}_{lane}", "views": calibration, "out_dir": RUN.dir("renders") / "warmup" / f"{arm}_{lane}", "log_path": RUN.dir("logs") / f"warmup_{arm}_{lane}.log", "cache": None} for lane in range(CAPTURE_WORKERS)}
    for key, result in renderstage.capture_many(warmups, workers=CAPTURE_WORKERS).items():
        WARMUP_ROWS.append({"launch": key, "arm": arm, "status": result.status, "elapsed_s": round(result.elapsed_s, 1), **start_spans(result.report)})
WARMUP = pd.DataFrame(WARMUP_ROWS)
RUN.write_text(RUN.dir("tables") / "lane_warmup.csv", WARMUP.to_csv(index=False), role="table")
display(WARMUP)
stage.done("MEASURED", launches=len(WARMUP), measured=int((WARMUP["status"] == "MEASURED").sum()))

# %% [markdown]
# ### 4.4 Path-Traced Captures
#
# Every launch renders the declared views at the release's calibrated exposure. A launch over the warm-up ceiling is evicted and rendered again once.

# %%
# render every launch as an in-allocation container step
SAMPLER.set_phase("capture")
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
stage = report.start("CAPTURE", launches=len(REQUESTS), workers=CAPTURE_WORKERS)
for request in REQUESTS.values():
    request["cache"] = CACHE
CAPTURE_STARTED = time.perf_counter()
RESULTS = renderstage.capture_many(REQUESTS, workers=CAPTURE_WORKERS)
RELAUNCHED = {}
for round_index in range(DEGRADED_RELAUNCHES):
    degraded = [key for key, result in RESULTS.items() if result.status == "MEASURED" and not normal_start(start_spans(result.report))]
    if not degraded:
        break
    print(f"[CAPTURE degraded] round={round_index + 1}/{DEGRADED_RELAUNCHES} launches={','.join(degraded)} max_warmup_s={MAX_WARMUP_S}", flush=True)
    for key in degraded:
        entry = CACHE.root / RESULTS[key].cache_key[: cache.KEY_PREFIX_CHARS]
        if RESULTS[key].cache_key and entry.is_dir():
            shutil.rmtree(entry)
            print(f"[CACHE evict] key={RESULTS[key].cache_key[:16]} launch={key} reason=abnormal_start", flush=True)
        RELAUNCHED[key] = RELAUNCHED.get(key, 0) + 1
    RESULTS.update(renderstage.capture_many({key: REQUESTS[key] for key in degraded}, workers=CAPTURE_WORKERS))
CAPTURE_ELAPSED_S = time.perf_counter() - CAPTURE_STARTED
launch_rows = []
for name, result in report.track(stage, list(RESULTS.items()), total=len(RESULTS)):
    spans = start_spans(result.report)
    readback = (result.report.get("kit") or {}).get("settings_readback") or {}
    held = result.report.get("launch_settings_after_open") or {}
    declared = {p: v for p, v in LAUNCHES[name]["settings"].items() if p.startswith("/")}
    launch_rows.append({"launch": name, "arm": LAUNCHES[name]["arm"], "lights_on": LAUNCHES[name]["lights_on"], "role": LAUNCHES[name]["role"], "status": result.status, "views": result.report.get("views", 0), "seconds": round(result.elapsed_s, 1), "relaunched": RELAUNCHED.get(name, 0), **spans,
                        "normal_start": normal_start(spans) if result.status == "MEASURED" else None, "denoiser_readback": readback.get("/rtx/pathtracing/optixDenoiser/enabled"), "denoiser_declared": REQUESTS[name]["knobs"][DENOISER_KNOB],
                        "settings_declared": json.dumps(declared), "settings_held": json.dumps(held), "settings_ok": all(held.get(p) == v for p, v in declared.items())})
LAUNCH_TABLE = pd.DataFrame(launch_rows)
RUN.write_text(RUN.dir("tables") / "launches.csv", LAUNCH_TABLE.to_csv(index=False), role="table")
display(LAUNCH_TABLE)
FAILED = LAUNCH_TABLE[~LAUNCH_TABLE["status"].isin(["MEASURED", "CACHED"])]
stage.done("MEASURED" if not len(FAILED) else "FAILED", launches=len(LAUNCH_TABLE), failed=len(FAILED), relaunched=len(RELAUNCHED), elapsed_s=round(CAPTURE_ELAPSED_S, 1))
if len(FAILED):
    raise RuntimeError(f"capture launches did not complete: {FAILED[['launch', 'status']].to_dict(orient='records')}")

# %% [markdown]
# ## 5. Readback
#
# Every view of every launch is read back with its sidecar and buffers; its pose is checked against the declared view and its luma and labelled-surface mask are kept on the device.

# %%
# read every view back and keep its luma and labelled-surface mask on the device
SAMPLER.set_phase("readback")
LUMA_WEIGHTS = xp.asarray(np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
LEVEL = QUANTA / 255.0
LUMA, LUMA_HDR, SUBJECT, view_rows = {}, {}, {}, []
stage = report.start("READBACK", launches=len(LAUNCHES), views=len(VIEWS))
for name in report.track(stage, list(LAUNCHES), total=len(LAUNCHES)):
    for view in VIEWS:
        loaded = renders.load_view(RESULTS[name].out_dir, view["name"])
        sidecar = loaded["sidecar"]
        rgb = xp.asarray(loaded["arrays"]["rgb"])
        semantic = xp.asarray(loaded["arrays"]["semantic_segmentation"])
        depth = xp.asarray(loaded["arrays"]["distance_to_camera"])
        id_labels = loaded["labels"]["annotators"]["semantic_segmentation"]["idToLabels"]
        background = [int(i) for i, e in id_labels.items() if e.get("class", "") in ("BACKGROUND", "UNLABELLED")]
        subject = ~xp.isin(semantic, xp.asarray(background)) & xp.isfinite(depth) & (depth > 0)
        LUMA[(name, view["name"])] = (rgb[..., :3].astype(xp.float32) / 255.0) @ LUMA_WEIGHTS
        SUBJECT[(name, view["name"])] = subject
        if HDR_ANNOTATOR in loaded["arrays"]:
            LUMA_HDR[(name, view["name"])] = xp.asarray(loaded["arrays"][HDR_ANNOTATOR])[..., :3].astype(xp.float32) @ LUMA_WEIGHTS
        accumulation = sidecar["accumulation"]
        # the frame reaches the smaller of the read-back limits and its iterations times the per-iteration count (D-mmaciejewski-002)
        limits = [int(accumulation[key]) for key in ("total_spp_limit", "clamp_spp_limit") if int(accumulation.get(key, 0)) > 0]
        reached = min([int(sidecar["iterations"]) * int(accumulation["per_iteration_spp"]), *limits])
        view_rows.append({"launch": name, "view": view["name"], "pose_ok": bool(np.allclose(sidecar["position"], view["position"], atol=POSE_ATOL) and np.allclose(sidecar["look_at"], view["look_at"], atol=POSE_ATOL)), "renderer": sidecar["renderer"], "effective_spp": int(sidecar["accumulation"]["effective_spp"]), "reached_spp": reached, "declared_spp": REQUESTS[name]["total_spp"], "hdr": HDR_ANNOTATOR in loaded["arrays"],
                          "rgb_nonzero": bool(rgb[..., :3].any()), "subject_fraction": float(subject.mean()), "subject_luma_mean": float(LUMA[(name, view["name"])][subject].mean()) if bool(subject.any()) else float("nan")})
VIEW_TABLE = pd.DataFrame(view_rows)
RUN.write_text(RUN.dir("tables") / "views.csv", VIEW_TABLE.to_csv(index=False), role="table")
display(VIEW_TABLE.groupby("launch", as_index=False).agg(views=("view", "count"), pose_ok=("pose_ok", "all"), declared_spp=("declared_spp", "first"), reached_spp=("reached_spp", "min"), hdr=("hdr", "all"), subject_luma_mean=("subject_luma_mean", "mean")))
stage.done("MEASURED", frames=len(VIEW_TABLE), pose_ok=int(VIEW_TABLE["pose_ok"].sum()), hdr_frames=len(LUMA_HDR), spp_mismatch=int((VIEW_TABLE["reached_spp"] != VIEW_TABLE["declared_spp"]).sum()))

# %% [markdown]
# ## 6. Attribution
#
# ### 6.1 Lights On Against Lights Off
#
# For every arm and view, the lights-on frame minus the lights-off frame of the same arm. Added light can only brighten a physical scene, so the share of changed pixels that darken, and the signed mean change over labelled surface, are the readings. The repeat gives the same readings for two identical launches.

# %%
# measure the signed lights-on minus lights-off difference per arm and view on the device
def signed_reading(on: str, off: str, view: str, luma: dict | None = None) -> dict:
    """Changed share, darker share and signed means of one lights-on minus lights-off pair over the frame and the labelled surface."""
    luma = LUMA if luma is None else luma
    diff = luma[(on, view)] - luma[(off, view)]
    subject = SUBJECT[(off, view)]
    changed = xp.abs(diff) >= LEVEL
    darker = diff <= -LEVEL
    off_mean = float(luma[(off, view)][subject].mean()) if bool(subject.any()) else float("nan")
    signed = float(diff[subject].mean()) if bool(subject.any()) else float("nan")
    return {"changed_fraction": float(changed.mean()), "darker_fraction": float(darker.mean()), "darker_share_of_changed": float(darker.sum() / changed.sum()) if bool(changed.any()) else float("nan"),
            "brighter_fraction": float((diff >= LEVEL).mean()), "subject_signed_mean": signed, "subject_relative_mean": signed / off_mean if off_mean else float("nan"), "abs_mean": float(xp.abs(diff).mean())}


rows = []
# the eight-bit rgb is clipped at full white; the unclipped colour, when captured for every frame, gives the same readings without the clip
BUFFERS = {"rgb": LUMA, **({"hdr": LUMA_HDR} if len(LUMA_HDR) == len(LUMA) else {})}
stage = report.start("ATTRIBUTION", arms=len(ARM_SETTINGS), views=len(VIEWS), level=LEVEL, buffers=",".join(BUFFERS))
for buffer, luma in report.track(stage, list(BUFFERS.items()), total=len(BUFFERS)):
    for arm in ARM_SETTINGS:
        for view in VIEWS:
            rows.append({"buffer": buffer, "pair": "lights_on_minus_off", "arm": arm, "view": view["name"], **signed_reading(f"{arm}__lights_on", f"{arm}__lights_off", view["name"], luma)})
    for view in VIEWS:
        rows.append({"buffer": buffer, "pair": "repeat", "arm": first_arm, "view": view["name"], **signed_reading(f"{first_arm}__lights_on__repeat", f"{first_arm}__lights_on", view["name"], luma)})
    for arm in ARM_SETTINGS:
        if arm == first_arm:
            continue
        for view in VIEWS:
            rows.append({"buffer": buffer, "pair": f"{arm}_minus_{first_arm}_lights_off", "arm": arm, "view": view["name"], **signed_reading(f"{arm}__lights_off", f"{first_arm}__lights_off", view["name"], luma)})
ATTRIBUTION = pd.DataFrame(rows)
ATTRIBUTION_PATH = RUN.write_text(RUN.dir("tables") / "attribution.csv", ATTRIBUTION.to_csv(index=False), role="table")
SUMMARY_TABLE = ATTRIBUTION.groupby(["buffer", "pair", "arm"], as_index=False).agg(views=("view", "count"), changed_median=("changed_fraction", "median"), changed_max=("changed_fraction", "max"), darker_share_median=("darker_share_of_changed", "median"), relative_mean_median=("subject_relative_mean", "median"), relative_mean_min=("subject_relative_mean", "min"), relative_mean_max=("subject_relative_mean", "max"))
RUN.write_text(RUN.dir("tables") / "attribution_summary.csv", SUMMARY_TABLE.to_csv(index=False), role="table")
display(SUMMARY_TABLE)
stage.done("MEASURED", rows=len(ATTRIBUTION), table=ATTRIBUTION_PATH.name)

# %% [markdown]
# ### 6.2 Attribution Figure
#
# Per arm, the changed share and the darker share of each view's lights-on minus lights-off difference, beside the repeat.

# %%
# draw the changed and darker shares per arm and view
print(f"[FIGURE before] arms={len(ARM_SETTINGS)} views={len(VIEWS)}")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
on_off = ATTRIBUTION[(ATTRIBUTION["buffer"] == "rgb") & ATTRIBUTION["pair"].isin(["lights_on_minus_off", "repeat"])].copy()
on_off["series"] = np.where(on_off["pair"] == "repeat", "repeat", on_off["arm"])
on_off.pivot(index="view", columns="series", values="changed_fraction").plot(kind="bar", ax=axes[0], width=0.85)
on_off.pivot(index="view", columns="series", values="darker_fraction").plot(kind="bar", ax=axes[1], width=0.85)
axes[0].set(title="share of pixels changed by the inspector's lights", ylabel="changed share", xlabel="declared view")
axes[1].set(title="share of pixels darkened by the inspector's lights", ylabel="darker share", xlabel="declared view")
for ax in axes:
    ax.legend(fontsize=7)
fig.tight_layout()
FIGURE = figures.publish(fig, RUN.dir("figures") / "attribution.png", subject="changed and darkened pixel shares of lights on minus lights off per arm and view, with the repeat", sidecar={"summary": SUMMARY_TABLE.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE}")

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance
#
# The run is accepted when every launch rendered normally with its declared settings held, every frame matches its declared view at the declared samples, and every reading exists. Which arm removes the darkening is the finding, not a criterion.

# %%
# record the acceptance criteria
SAMPLER.set_phase("acceptance")
FRESH = LAUNCH_TABLE[LAUNCH_TABLE["status"] == "MEASURED"]
ACCEPT.record("FA-01", "Every launch rendered with its declared settings held after the stage opened and its declared denoiser state read back", passed=bool(LAUNCH_TABLE["settings_ok"].all()) and bool((LAUNCH_TABLE["denoiser_readback"] == LAUNCH_TABLE["denoiser_declared"]).all()), measured=f"launches={len(LAUNCH_TABLE)} settings_ok={int(LAUNCH_TABLE['settings_ok'].sum())} denoiser_match={int((LAUNCH_TABLE['denoiser_readback'] == LAUNCH_TABLE['denoiser_declared']).sum())}", evidence="tables/launches.csv")
ACCEPT.record("FA-02", "Every launch rendered in this run started normally, its shader warm-up and stage load within the ceiling", passed=bool(len(FRESH)) and bool(FRESH["normal_start"].fillna(False).all()), measured=f"measured={len(FRESH)} shader_warmup_s_max={FRESH['shader_warmup_s'].max()} stage_load_s_max={FRESH['stage_load_s'].max()} ceiling_s={MAX_WARMUP_S}", evidence="tables/launches.csv")
ACCEPT.record("FA-03", "Every frame is rendered at its declared pose under path tracing and reaches its arm's declared samples", passed=bool(VIEW_TABLE["pose_ok"].all()) and bool((VIEW_TABLE["renderer"] == "PathTracing").all()) and bool((VIEW_TABLE["reached_spp"] == VIEW_TABLE["declared_spp"]).all()) and bool(VIEW_TABLE["rgb_nonzero"].all()), measured=f"frames={len(VIEW_TABLE)} pose_ok={int(VIEW_TABLE['pose_ok'].sum())} declared_spp={sorted(VIEW_TABLE['declared_spp'].unique().tolist())} spp_mismatch={int((VIEW_TABLE['reached_spp'] != VIEW_TABLE['declared_spp']).sum())}", evidence="tables/views.csv")
ACCEPT.record("FA-04", "The lights-on minus lights-off reading exists for every arm and view, with this run's repeat", passed=int((ATTRIBUTION["pair"] == "lights_on_minus_off").sum()) == len(ARM_SETTINGS) * len(VIEWS) * len(BUFFERS) and int((ATTRIBUTION["pair"] == "repeat").sum()) == len(VIEWS) * len(BUFFERS), measured=f"rows={len(ATTRIBUTION)} arms={len(ARM_SETTINGS)} views={len(VIEWS)} buffers={','.join(BUFFERS)} repeat_changed_max={ATTRIBUTION.loc[ATTRIBUTION['pair'] == 'repeat', 'changed_fraction'].max():.2e}", evidence="tables/attribution.csv")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} path={ACCEPTANCE_PATH}")

# %% [markdown]
# ### 7.2 Compute
#
# Compute across the phases, from the sampler.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
SAMPLER.write(RUN.dir("reports") / "telemetry.parquet")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase", sidecar={"phases": PHASES.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 7.3 Close-Out
#
# The headline readings and the artifact paths a reviewer needs.

# %%
# close the run with the headline readings and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
HEADLINE = SUMMARY_TABLE[SUMMARY_TABLE["pair"] == "lights_on_minus_off"].assign(key=lambda d: d["buffer"] + ":" + d["arm"]).set_index("key")[["changed_median", "darker_share_median", "relative_mean_median"]].to_dict(orient="index")
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "package": str(PACKAGE), "target": TARGET, "scenario": SCENARIO, "preset": PRESET, "arms": ARM_SETTINGS, "launches": len(LAUNCH_TABLE), "frames": len(VIEW_TABLE),
           "headline": HEADLINE, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "capture_elapsed_s": round(CAPTURE_ELAPSED_S, 1), "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} launches={SUMMARY['launches']} frames={SUMMARY['frames']} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH}")
