# %% [markdown]
# # Inspector V2 Baseline V1
#
# Inspector physics study, experiment `inspector_v2_baseline_v1`, task cards G1-23, G1-14 and G1-27. The published v2 inspector photographs the shadow side of JWST under `sunshield_backlit` and of Roman under `grazing_relief` from recorded survey poses, through its own navigation camera, with its floodlights off and aimed at what the camera sees, at the daylight exposure its camera record declares and at the shadow exposure its floodlight requirement derives. The paired frames are the baseline the inspector v3 payload must beat. Protocol `research/studies/inspector_physics/protocols/inspector_v2_baseline_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Poses, Aim & Capture Modes](#3-poses-aim--capture-modes)
# - [4. Rendering](#4-rendering)
# - [5. Readback](#5-readback)
# - [6. Paired Comparisons](#6-paired-comparisons)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness, the capture library and the inspector aiming and exposure modules.

# %%
# imports
import hashlib  # file digests
import json  # records and sidecars
import os  # environment knobs and attempt binding
import platform  # runtime identity
import subprocess  # the aim candidate writer
import sys  # interpreter identity
import time  # wall-clock
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays and the bootstrap
import pandas as pd  # tables
from IPython.display import display  # dataframe display
from pxr import Usd  # the preset Sun intensity from the composed scene

import dtlib  # package root
from dtlib import acceptance, allocation, cache, config, figures, perf, renders, renderstage, report, run, telemetry  # harness
from observatory import inspector_exposure  # daylight, shadow and HDR capture modes

try:
    import cupy as cp  # device arrays for per-pixel measurements
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "inspector_v2_baseline_v1"
STUDY = "inspector_physics"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The capture runs as a container step inside this allocation and every per-pixel reduction runs on the same granted device.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids):
    raise RuntimeError(f"no granted device (in_allocation={GRANTED.in_allocation}); run inside a shard grant")
if cp is None:
    raise RuntimeError("cupy is absent from this kernel; the per-pixel measurements of this run belong on the granted device")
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
# Every input and tunable, frozen before anything renders.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
MISSION_SCENE = Path(K("VB_MISSION_SCENE", "/data/shared/assets/digital_twin/mission_scene/versions/v3/mission_scene_v3.usda"))
ENGINEERING = Path(K("VB_ENGINEERING", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/engineering.json"))
DESIGN = Path(K("VB_DESIGN", "/data/shared/assets/digital_twin/inspector_microsat/versions/v2/design/inspector_design_v2.json"))
POSE_FILES = [Path(p) for p in K("VB_POSES", "").split(",") if p]
CAMERA_MOUNT = K("VB_CAMERA_MOUNT", "PortNavigation")
SUN_PRIM = K("VB_SUN_PRIM", "/World/Environment/Sun")
RESOLUTION_SCALE = K("VB_RESOLUTION_SCALE", 0.5, float)
TOTAL_SPP = K("VB_TOTAL_SPP", 128, int, units="samples")
SPP_PER_ITERATION = K("VB_SPP_PER_ITERATION", 128, int, units="samples")
HDR_STEP_STOPS = K("VB_HDR_STEP_STOPS", 2.0, float, units="stops")
DARK_QUANTA = K("VB_DARK_QUANTA", 1.0, float, units="quanta")
CLIP_QUANTA = K("VB_CLIP_QUANTA", 254.5, float, units="quanta")
LIT_MIN_FRACTION = K("VB_LIT_MIN_FRACTION", 0.02, float, units="fraction")
BOOTSTRAP_DRAWS = K("VB_BOOTSTRAP_DRAWS", 10000, int, units="draws")
CI_LEVEL = K("VB_CI_LEVEL", 0.95, float)
LAMP_SIGNAL_MIN = K("VB_LAMP_SIGNAL_MIN", 0.01, float, units="fraction")
INSPECTOR_ROOT = K("VB_INSPECTOR_ROOT", "/World/Inspector")
ANNOTATORS = K("VB_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation,HdrColor")
CAPTURE_WORKERS = K("VB_CAPTURE_WORKERS", 1, int, units="workers")
REQUIRED_MIB = K("VB_REQUIRED_MIB", 8400, int, units="MiB")
CAPTURE_TIMEOUT_S = K("VB_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
CACHE_ENABLED = K("VB_CACHE_ENABLED", True, config.as_bool)
THUMBNAIL_STRIDE = K("VB_THUMBNAIL_STRIDE", 4, int, units="px")
FIGURE_DPI = K("VB_FIGURE_DPI", 150, int, units="dpi")
TEST_POSES_PER_TARGET = K("VB_TEST_POSES_PER_TARGET", 1, int)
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
RENDER_DENOISER = K("RENDER_DENOISER", False, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
CONFIG_HASH = K.freeze()
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables", "stages", "renders", "logs"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
DARK_LEVEL = DARK_QUANTA / 255.0
CLIP_LEVEL = CLIP_QUANTA / 255.0
print(f"[PARAMS] mode={RUN_MODE} spp={TOTAL_SPP} scale={RESOLUTION_SCALE} mount={CAMERA_MOUNT} launch_f_number={EXPOSURE_F_NUMBER} iso={EXPOSURE_FILM_ISO} denoiser={RENDER_DENOISER} pose_files={len(POSE_FILES)} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")
print(f"[PARAMS thresholds] dark_level={DARK_LEVEL:.5f} clip_level={CLIP_LEVEL:.5f} lit_min={LIT_MIN_FRACTION} lamp_signal_min={LAMP_SIGNAL_MIN} bootstrap={BOOTSTRAP_DRAWS} ci={CI_LEVEL} hdr_step_stops={HDR_STEP_STOPS} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB}")

# %% [markdown]
# ## 3. Poses, Aim & Capture Modes
#
# ### 3.1 Inputs
#
# The pose tables and their manifests, the published scene, the camera record and the floodlight design are hashed before use.

# %%
# hash every input and read the poses
SAMPLER.set_phase("inputs")
manifests = [p.with_name(p.stem + ".manifest.json") for p in POSE_FILES]
INPUT_FILES = [MISSION_SCENE, ENGINEERING, DESIGN, *POSE_FILES, *manifests]
INPUTS = pd.DataFrame([{"file": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in INPUT_FILES])
RUN.write_text(RUN.dir("tables") / "inputs.csv", INPUTS.to_csv(index=False), role="table")
POSES = pd.concat([pd.read_csv(p) for p in POSE_FILES], ignore_index=True)
if RUN_MODE == "test":
    POSES = POSES.groupby("target", group_keys=False).head(TEST_POSES_PER_TARGET).reset_index(drop=True)
POSE_MANIFESTS = {json.loads(m.read_text(encoding="utf-8"))["target"]: json.loads(m.read_text(encoding="utf-8")) for m in manifests}
display(INPUTS)
display(POSES[["pose", "target", "preset", "time_s", "range_m", "sun_angle_deg"]])
print(f"[INPUTS] files={len(INPUTS)} poses={len(POSES)} targets={sorted(POSES['target'].unique())} cold_angle_rule={[m['rule']['cold_angle_deg'] for m in POSE_MANIFESTS.values()]} encounters={[m['encounter'].rsplit('/', 1)[-1][:12] for m in POSE_MANIFESTS.values()]}")

# %% [markdown]
# ### 3.2 Aim Candidate
#
# The candidate layer sublayers the published mission scene; every pose variant is checked on the composed stage for the camera boresight and each lamp's emission direction.

# %%
# write the aim candidate for these poses and read its receipt
CANDIDATE = RUN.dir("stages") / "mission_scene_v3_aim_candidate.usda"
RECEIPT_PATH = RUN.dir("stages") / "aim_candidate_receipt.json"
pose_subset = RUN.dir("stages") / "poses_rendered.csv"
POSES.to_csv(pose_subset, index=False)
command = [sys.executable, str(TEAM_ROOT / "tools" / "observatory" / "mission_scene_aim_candidate.py"), "--mission-scene", str(MISSION_SCENE), "--engineering", str(ENGINEERING), "--camera-mount", CAMERA_MOUNT, "--poses", str(pose_subset), "--out", str(CANDIDATE), "--receipt", str(RECEIPT_PATH)]
print(f"[AIM before] poses={len(POSES)} mount={CAMERA_MOUNT} out={CANDIDATE}")
completed = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(TEAM_ROOT / "src")}, check=False)
print(completed.stdout.strip().splitlines()[-1] if completed.stdout else "")
if completed.returncode != 0:
    raise RuntimeError(f"aim candidate refused: {completed.stderr.strip()[-2000:]}")
RECEIPT = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
RUN.register(CANDIDATE, role="usd")
RUN.register(RECEIPT_PATH, role="report")
AIM = pd.DataFrame([{"pose": r["pose"], "camera_error_deg": r["camera"]["boresight_error_deg"], "lamp_error_max_deg": max(l["error_deg"] for l in r["lamps"]), "range_m": r["camera"]["range_m"], "pan_deg": [round(l["pan_deg"], 2) for l in r["lamps"]], "tilt_deg": [round(l["tilt_deg"], 2) for l in r["lamps"]]} for r in RECEIPT["records"]])
display(AIM)
print(f"[AIM] poses={len(AIM)} worst_error_deg={RECEIPT['worst_error_deg']:.2e} tolerance_deg={RECEIPT['tolerance_deg']} lamp_variants={RECEIPT['lamp_variant_set']['variants']}")

# %% [markdown]
# ### 3.3 Capture Modes
#
# The daylight setting is the camera record's resolved exposure; the shadow setting is the floodlight requirement's widest aperture and blur-limited time; each renders at the launch f-number as its equivalent exposure time.

# %%
# derive the capture modes and their equivalent exposure times
ENGINEERING_RECORD = json.loads(ENGINEERING.read_text(encoding="utf-8"))
DESIGN_RECORD = json.loads(DESIGN.read_text(encoding="utf-8"))
CAMERA = ENGINEERING_RECORD["camera"]
MOUNT = next(m for m in CAMERA["mounts"] if m["name"] == CAMERA_MOUNT)
SCENE_STAGE = Usd.Stage.Open(str(MISSION_SCENE))
SUN_LUX = float(SCENE_STAGE.GetPrimAtPath(SUN_PRIM).GetAttribute("inputs:intensity").Get())
MODES = inspector_exposure.capture_modes(CAMERA, DESIGN_RECORD, SUN_LUX, hdr_step_stops=HDR_STEP_STOPS)
MODE_TABLE = pd.DataFrame([{"mode": name, "exposure_s": MODES[name]["exposure_s"], "f_number": MODES[name]["f_number"], "iso": MODES[name]["iso"], "ev": MODES[name]["ev"], "equivalent_s_at_launch": inspector_exposure.equivalent_time(MODES[name]["exposure_s"], MODES[name]["f_number"], EXPOSURE_F_NUMBER), "basis": MODES[name]["basis"]} for name in ("daylight", "shadow")])
RUN.write_text(RUN.dir("tables") / "capture_modes.csv", MODE_TABLE.to_csv(index=False), role="table")
RUN.write_json(RUN.dir("tables") / "hdr_bracket.json", {"bracket": MODES["hdr_bracket"], "stops_between": MODES["stops_between"], "required_illuminance_lux": MODES["required_illuminance_lux"]}, role="table")
display(MODE_TABLE)
print(f"[MODES] sun_lux={SUN_LUX:.1f} required_lux={MODES['required_illuminance_lux']:.2f} stops_between={MODES['stops_between']:.3f} bracket_frames={len(MODES['hdr_bracket'])} launch_f={EXPOSURE_F_NUMBER}")

# %% [markdown]
# ### 3.4 Views
#
# Every pose renders lamps off and on at both exposures from the mount's entrance pupil, with the target, lighting preset, pose and lamp selections carried as variants. Each target also renders one sunlit reference from the Sun's side at the daylight exposure; it leads its launch so the capture's exposure probe reads a lit frame.

# %%
# lay out the paired views
WIDTH = int(round(CAMERA["resolution_pixels"][0] * RESOLUTION_SCALE))
HEIGHT = int(round(CAMERA["resolution_pixels"][1] * RESOLUTION_SCALE))
APERTURE_H_MM = CAMERA["resolution_pixels"][0] * CAMERA["pixel_pitch_m"] * 1e3
APERTURE_V_MM = CAMERA["resolution_pixels"][1] * CAMERA["pixel_pitch_m"] * 1e3
FOCAL_MM = CAMERA["focal_length_m"] * 1e3
CLEARANCE_M = float(CAMERA["entrance_pupil_clearance_m"]["value"])
POSE_OF = {r["pose"]: r for r in RECEIPT["records"]}
VIEWS = {target: [] for target in POSES["target"].unique()}
daylight_s = float(MODE_TABLE.set_index("mode").loc["daylight", "equivalent_s_at_launch"])
for target in VIEWS:
    manifest = POSE_MANIFESTS[target]
    centre, toward = np.asarray(manifest["target_centre"]), np.asarray(manifest["toward_sun"])
    reach = float(POSES[POSES["target"] == target]["range_m"].mean())
    preset = POSES[POSES["target"] == target]["preset"].iloc[0]
    VIEWS[target].append({"name": f"{target}__sunlit_reference", "position": (centre + reach * toward).tolist(), "look_at": centre.tolist(), "up": [1.0, 0.0, 0.0] if abs(toward[2]) > 0.9 else [0.0, 0.0, 1.0], "exposure_time_s": daylight_s, "focal_length_mm": FOCAL_MM,
                          "horizontal_aperture_mm": APERTURE_H_MM, "vertical_aperture_mm": APERTURE_V_MM, "variant": {"set": "inspector_pose", "selection": RECEIPT["default_variant"]},
                          "auxiliary_variants": [{"prim": "/World", "set": "target", "selection": target}, {"prim": "/World/Environment", "set": "lighting", "selection": preset}, {"prim": INSPECTOR_ROOT, "set": "lamps", "selection": "off"}], "require_semantic_classes": 1})
views_stage = report.start("VIEWS", poses=len(POSES), conditions=4)
for row in report.track(views_stage, list(POSES.itertuples()), total=len(POSES)):
    record = POSE_OF[row.pose]
    eye = np.asarray(record["camera"]["eye"]) + CLEARANCE_M * np.asarray(record["camera"]["boresight"])
    for lamps in ("off", "on"):
        for mode in ("daylight", "shadow"):
            exposure = float(MODE_TABLE.set_index("mode").loc[mode, "equivalent_s_at_launch"])
            VIEWS[row.target].append({"name": f"{row.pose}__{lamps}__{mode}", "position": eye.tolist(), "look_at": record["look_at"], "up": record["camera"]["up"], "exposure_time_s": exposure, "focal_length_mm": FOCAL_MM,
                                      "horizontal_aperture_mm": APERTURE_H_MM, "vertical_aperture_mm": APERTURE_V_MM, "variant": {"set": "inspector_pose", "selection": row.pose},
                                      "auxiliary_variants": [{"prim": "/World", "set": "target", "selection": row.target}, {"prim": "/World/Environment", "set": "lighting", "selection": row.preset}, {"prim": INSPECTOR_ROOT, "set": "lamps", "selection": lamps}], "require_semantic_classes": 1})
VIEW_PLAN = pd.DataFrame([{"target": t, "view": v["name"], "exposure_time_s": v["exposure_time_s"], "eye": [round(c, 4) for c in v["position"]], "look_at": [round(c, 4) for c in v["look_at"]]} for t, vs in VIEWS.items() for v in vs])
RUN.write_text(RUN.dir("tables") / "view_plan.csv", VIEW_PLAN.to_csv(index=False), role="table")
views_stage.done("MEASURED", views=len(VIEW_PLAN), frame=f"{WIDTH}x{HEIGHT}", focal_mm=FOCAL_MM, clearance_m=CLEARANCE_M)
print(f"[VIEWS] views={len(VIEW_PLAN)} per_target={ {t: len(v) for t, v in VIEWS.items()} } aperture_mm={APERTURE_H_MM:.4f}x{APERTURE_V_MM:.4f}")

# %% [markdown]
# ## 4. Rendering
#
# ### 4.1 Admission & Requests
#
# One Kit launch per target renders every view of that target; the denoiser stays off and the sample count is the published validation contract.

# %%
# assert the grant and build one capture request per target
print(f"[REQUEST before] targets={len(VIEWS)} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB} granted_mib={GRANTED.budget_mib} cache={CACHE_ENABLED}")
allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} mission-scene captures at {WIDTH}x{HEIGHT}")
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
accumulate = ["--accumulate-total"] if TOTAL_SPP > SPP_PER_ITERATION else []
REQUESTS = {}
request_stage = report.start("REQUESTS", targets=len(VIEWS))
for target, views in report.track(request_stage, list(VIEWS.items()), total=len(VIEWS)):
    REQUESTS[target] = {"name": f"v2_baseline_{target}", "stage_path": CANDIDATE, "views": views, "out_dir": RUN.dir("renders") / target, "log_path": RUN.dir("logs") / f"capture_{target}.log",
                        "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": dict(K.values()), "exposure_mode": "fixed", "exposure_time_s": float(views[0]["exposure_time_s"]), "calibration_view": views[0]["name"],
                        "annotators": ANNOTATORS, "require_semantic_classes": 1, "timeout_s": CAPTURE_TIMEOUT_S, "cache": CACHE, "extra_flags": ["--variant-prim", INSPECTOR_ROOT, "--no-fail-on-saturated", *accumulate]}
request_stage.done("MEASURED", launches=len(REQUESTS))
print(f"[REQUEST] launches={len(REQUESTS)} views={sum(len(r['views']) for r in REQUESTS.values())} spp={TOTAL_SPP} accumulate={bool(accumulate)} stage={CANDIDATE.name}")

# %% [markdown]
# ### 4.2 Path-Traced Captures
#
# The launches run as in-allocation container steps, as many at once as the measured worker count.

# %%
# render every target
SAMPLER.set_phase("capture")
CAPTURE_STARTED = time.perf_counter()
RESULTS = renderstage.capture_many(REQUESTS, workers=CAPTURE_WORKERS)
CAPTURE_ELAPSED_S = time.perf_counter() - CAPTURE_STARTED
LAUNCH = pd.DataFrame([{"target": t, "status": r.status, "views": r.report.get("views", 0), "seconds": round(r.elapsed_s, 1), "cache_key": r.cache_key[:16], "denoiser_readback": ((r.report.get("kit") or {}).get("settings_readback") or {}).get("/rtx/pathtracing/optixDenoiser/enabled")} for t, r in RESULTS.items()])
display(LAUNCH)
print(f"[CAPTURE] launches={len(RESULTS)} ok={sum(r.ok for r in RESULTS.values())} elapsed_s={CAPTURE_ELAPSED_S:.1f}")
failed = {t: r.reason for t, r in RESULTS.items() if not r.ok}
if failed:
    raise RuntimeError(f"captures did not complete: {failed}")

# %% [markdown]
# ## 5. Readback
#
# Every frame is read back with its sidecar; luma, labelled surface and the inspector's own pixels stay on the device.

# %%
# read every frame and measure it on the device
SAMPLER.set_phase("readback")
LUMA_W = xp.asarray(np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
FRAMES, THUMBS, rows = {}, {}, []
stage = report.start("READBACK", views=len(VIEW_PLAN), device=GRANTED.device_uuids[0])
for target, views in VIEWS.items():
    for view in report.track(stage, views, total=len(views)):
        loaded = renders.load_view(RESULTS[target].out_dir, view["name"])
        side = loaded["sidecar"]
        labels = (loaded["labels"] or {}).get("annotators") or {}
        parts = view["name"].split("__")
        pose, lamps, mode = (parts[0], parts[1], parts[2]) if len(parts) == 3 else (parts[1], "off", "daylight")
        rgb = xp.asarray(loaded["arrays"]["rgb"])[..., :3].astype(xp.float32) / 255.0
        hdr = xp.asarray(loaded["arrays"]["HdrColor"])[..., :3].astype(xp.float32) @ LUMA_W
        depth = xp.asarray(loaded["arrays"]["distance_to_camera"])
        background = [int(i) for i, e in labels["semantic_segmentation"]["idToLabels"].items() if e.get("class", "") in ("BACKGROUND", "UNLABELLED")]
        own = [int(i) for i, p in labels["instance_segmentation"]["idToLabels"].items() if str(p).startswith(INSPECTOR_ROOT)]
        inspector = xp.isin(xp.asarray(loaded["arrays"]["instance_segmentation"]), xp.asarray(own)) if own else xp.zeros(depth.shape, dtype=bool)
        subject = ~xp.isin(xp.asarray(loaded["arrays"]["semantic_segmentation"]), xp.asarray(background)) & xp.isfinite(depth) & (depth > 0) & ~inspector
        luma = rgb @ LUMA_W
        n = int(subject.sum())
        FRAMES[view["name"]] = {"luma": luma, "hdr": hdr, "subject": subject}
        THUMBS[view["name"]] = cp.asnumpy(rgb[::THUMBNAIL_STRIDE, ::THUMBNAIL_STRIDE])
        aux = {s["prim"]: s["selection"] for s in side.get("auxiliary_variants", [])}
        rows.append({"target": target, "pose": pose, "lamps": lamps, "mode": mode, "view": view["name"], "renderer": side["renderer"], "effective_spp": int(side["accumulation"]["effective_spp"]), "exposure_time_s": float(side["exposure"]["exposure_time_s"]),
                     "pose_ok": bool(np.allclose(side.get("position"), view["position"], atol=1e-6) and np.allclose(side.get("look_at"), view["look_at"], atol=1e-6)), "variants_ok": side.get("variant") == view["variant"] and aux == {s["prim"]: s["selection"] for s in view["auxiliary_variants"]},
                     "subject_fraction": n / subject.size, "inspector_fraction": float(inspector.mean()), "dark_fraction": float((luma[subject] < DARK_LEVEL).mean()) if n else float("nan"), "lit_fraction": float((luma[subject] >= DARK_LEVEL).mean()) if n else float("nan"),
                     "clipped_fraction": float((rgb[subject].max(axis=-1) >= CLIP_LEVEL).mean()) if n else float("nan"), "subject_median": float(xp.median(luma[subject])) if n else float("nan"), "render_s": float(side["timing"]["render_s"])})
    stage.step(target=target, frames=sum(1 for r in rows if r["target"] == target))
ALL_FRAMES = pd.DataFrame(rows)
RUN.write_text(RUN.dir("tables") / "view_quality.csv", ALL_FRAMES.to_csv(index=False), role="table")
REFERENCE = ALL_FRAMES[ALL_FRAMES["pose"] == "sunlit_reference"]
QUALITY = ALL_FRAMES[ALL_FRAMES["pose"] != "sunlit_reference"].reset_index(drop=True)
print(f"[REFERENCE] sunlit frames={len(REFERENCE)} dark_fraction={REFERENCE['dark_fraction'].round(4).tolist()} clipped={REFERENCE['clipped_fraction'].round(4).tolist()}")
display(QUALITY.groupby(["target", "lamps", "mode"], as_index=False).agg(frames=("view", "count"), dark_fraction_mean=("dark_fraction", "mean"), clipped_fraction_mean=("clipped_fraction", "mean"), subject_fraction_min=("subject_fraction", "min"), inspector_fraction_max=("inspector_fraction", "max")))
stage.done("MEASURED", frames=len(ALL_FRAMES), path_traced=int((ALL_FRAMES["renderer"] == "PathTracing").sum()), spp=sorted(ALL_FRAMES["effective_spp"].unique().tolist()))

# %% [markdown]
# ## 6. Paired Comparisons
#
# ### 6.1 Lamp Effect Per Pose
#
# On each pose the surface the Sun leaves dark at the daylight exposure is followed into the shadow exposure, with and without the lamps, on the same labelled pixels.

# %%
# pair every pose's frames on its own labelled surface
paired_rows = []
pair_stage = report.start("PAIRS", poses=len(POSES))
for row in report.track(pair_stage, list(POSES.itertuples()), total=len(POSES)):
    f = {(lamps, mode): FRAMES[f"{row.pose}__{lamps}__{mode}"] for lamps in ("off", "on") for mode in ("daylight", "shadow")}
    subject = f[("off", "daylight")]["subject"]
    dark_day = subject & (f[("off", "daylight")]["luma"] < DARK_LEVEL)
    nd = int(dark_day.sum())
    lit_shadow_on = float((f[("on", "shadow")]["luma"][dark_day] >= DARK_LEVEL).mean()) if nd else float("nan")
    lit_shadow_off = float((f[("off", "shadow")]["luma"][dark_day] >= DARK_LEVEL).mean()) if nd else float("nan")
    rise = (f[("on", "shadow")]["hdr"] - f[("off", "shadow")]["hdr"])[dark_day]
    q = QUALITY.set_index("view")
    paired_rows.append({"target": row.target, "pose": row.pose, "range_m": row.range_m, "daylight_dark_share": nd / max(int(subject.sum()), 1),
                        "d_dark_daylight": q.loc[f"{row.pose}__on__daylight", "dark_fraction"] - q.loc[f"{row.pose}__off__daylight", "dark_fraction"], "d_dark_shadow": q.loc[f"{row.pose}__on__shadow", "dark_fraction"] - q.loc[f"{row.pose}__off__shadow", "dark_fraction"],
                        "lifted_shadow_lamps_off": lit_shadow_off, "lifted_shadow_lamps_on": lit_shadow_on, "lifted_by_lamps": lit_shadow_on - lit_shadow_off,
                        "lamp_signal_share": float((rise > DARK_LEVEL).mean()) if nd else float("nan"), "lamp_rise_median": float(xp.median(rise)) if nd else float("nan")})
PAIRED = pd.DataFrame(paired_rows)
RUN.write_text(RUN.dir("tables") / "paired.csv", PAIRED.to_csv(index=False), role="table")
display(PAIRED)
pair_stage.done("MEASURED", poses=len(PAIRED), lamp_signal_share_min=float(PAIRED["lamp_signal_share"].min()), lifted_by_lamps_mean=float(PAIRED["lifted_by_lamps"].mean()))

# %% [markdown]
# ### 6.2 Paired Intervals
#
# Paired bootstrap over poses within each target, seeded with the project seed.

# %%
# bootstrap the paired differences per target
RNG = np.random.default_rng(run.PROJECT_SEED)
interval_rows = []
alpha = (1.0 - CI_LEVEL) / 2.0
boot_stage = report.start("BOOTSTRAP", targets=PAIRED["target"].nunique(), draws=BOOTSTRAP_DRAWS)
for target, group in report.track(boot_stage, list(PAIRED.groupby("target")), total=PAIRED["target"].nunique()):
    for metric in ("d_dark_daylight", "d_dark_shadow", "lifted_by_lamps", "lamp_signal_share"):
        values = group[metric].to_numpy(dtype=float)
        draws = RNG.choice(values, size=(BOOTSTRAP_DRAWS, len(values)), replace=True).mean(axis=1)
        interval_rows.append({"target": target, "metric": metric, "poses": len(values), "mean": float(values.mean()), "ci_low": float(np.quantile(draws, alpha)), "ci_high": float(np.quantile(draws, 1.0 - alpha))})
INTERVALS = pd.DataFrame(interval_rows)
RUN.write_text(RUN.dir("tables") / "paired_intervals.csv", INTERVALS.to_csv(index=False), role="table")
boot_stage.done("MEASURED", rows=len(INTERVALS))
display(INTERVALS)
print(f"[INTERVALS] targets={INTERVALS['target'].nunique()} metrics={INTERVALS['metric'].nunique()} draws={BOOTSTRAP_DRAWS} ci={CI_LEVEL}")

# %% [markdown]
# ### 6.3 Baseline Figure
#
# The first pose of each target in all four conditions, and every target's dark fraction by condition.

# %%
# draw the paired frames and the dark fractions
print(f"[FIGURE before] targets={len(VIEWS)} frames_per_row=4 thumbnails={len(THUMBS)}")
targets = list(VIEWS)
fig = plt.figure(figsize=(18, 4.2 * (len(targets) + 1)))
grid = fig.add_gridspec(len(targets) + 1, 4)
order = [("off", "daylight"), ("on", "daylight"), ("off", "shadow"), ("on", "shadow")]
for i, target in enumerate(targets):
    first = POSES[POSES["target"] == target]["pose"].iloc[0]
    for j, (lamps, mode) in enumerate(order):
        ax = fig.add_subplot(grid[i, j])
        ax.imshow(np.clip(THUMBS[f"{first}__{lamps}__{mode}"], 0.0, 1.0))
        d = QUALITY.set_index("view").loc[f"{first}__{lamps}__{mode}", "dark_fraction"]
        ax.set(title=f"{target} {first.rsplit('_', 1)[-1]}: lamps {lamps}, {mode} (dark {d:.3f})", xticks=[], yticks=[])
summary = QUALITY.groupby(["target", "lamps", "mode"], as_index=False)["dark_fraction"].mean()
for k, target in enumerate(targets):
    ax = fig.add_subplot(grid[len(targets), 2 * k:2 * k + 2])
    part = summary[summary["target"] == target]
    ax.bar([f"{r.lamps}/{r.mode}" for r in part.itertuples()], part["dark_fraction"])
    ax.set(title=f"{target}: mean dark fraction of labelled surface", ylim=(0, 1), ylabel="fraction")
fig.tight_layout()
FIGURE = figures.publish(fig, RUN.dir("figures") / "v2_baseline.png", subject="the v2 inspector's own view of the shadow side, lamps off and aimed at the daylight and shadow exposures, and the dark fraction by condition", sidecar={"summary": summary.to_dict(orient="records"), "intervals": INTERVALS.to_dict(orient="records"), "modes": MODE_TABLE.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE}")

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance
#
# The run is accepted when every frame rendered as declared at its declared pose and selections, the aim held, and the lamps visibly emit on the shadowed surface. The dark fractions are findings.

# %%
# record the acceptance criteria
SAMPLER.set_phase("acceptance")
ACCEPT.record("VB-01", "Every frame rendered path traced at the declared samples", passed=bool((ALL_FRAMES["renderer"] == "PathTracing").all()) and bool((ALL_FRAMES["effective_spp"] == TOTAL_SPP).all()) and len(ALL_FRAMES) == len(VIEW_PLAN), measured=f"frames={len(ALL_FRAMES)} of {len(VIEW_PLAN)} spp={sorted(ALL_FRAMES['effective_spp'].unique().tolist())}", evidence="tables/view_quality.csv")
ACCEPT.record("VB-02", "The composed camera and lamp aim errors are within tolerance for every pose", passed=RECEIPT["worst_error_deg"] <= RECEIPT["tolerance_deg"], measured=f"worst={RECEIPT['worst_error_deg']:.2e} deg tolerance={RECEIPT['tolerance_deg']}", evidence="stages/aim_candidate_receipt.json")
ACCEPT.record("VB-03", "Every frame matches its declared pose and variant selections", passed=bool(ALL_FRAMES["pose_ok"].all()) and bool(ALL_FRAMES["variants_ok"].all()), measured=f"pose_ok={int(ALL_FRAMES['pose_ok'].sum())} variants_ok={int(ALL_FRAMES['variants_ok'].sum())} of {len(ALL_FRAMES)}", evidence="tables/view_quality.csv")
ACCEPT.record("VB-04", "The lamps raise the shadow-exposure HdrColor on the daylight-dark surface of every pose", passed=bool((PAIRED["lamp_signal_share"] >= LAMP_SIGNAL_MIN).all()), measured=f"min_share={PAIRED['lamp_signal_share'].min():.4f} floor={LAMP_SIGNAL_MIN}", evidence="tables/paired.csv")
ACCEPT.record("VB-05", "Every condition of every pose has a dark-fraction reading", passed=bool(QUALITY["dark_fraction"].notna().all()) and len(QUALITY) == 4 * len(POSES), measured=f"readings={int(QUALITY['dark_fraction'].notna().sum())} expected={4 * len(POSES)}", evidence="tables/view_quality.csv")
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
means = QUALITY.groupby(["target", "lamps", "mode"])["dark_fraction"].mean()
HEADLINE = {**{f"{t}_dark_{l}_{m}": float(v) for (t, l, m), v in means.items()}, **{f"{r.target}_{r.metric}_mean": r.mean for r in INTERVALS.itertuples()}, "shadow_gain_over_daylight": MODES["shadow_gain_over_daylight"], "aim_worst_error_deg": RECEIPT["worst_error_deg"]}
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "candidate": str(CANDIDATE), "frames": len(ALL_FRAMES), "sunlit_reference_dark_fraction": REFERENCE.set_index("target")["dark_fraction"].to_dict(), "headline": HEADLINE, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "capture_elapsed_s": round(CAPTURE_ELAPSED_S, 1), "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([HEADLINE]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} frames={len(QUALITY)} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH}")
