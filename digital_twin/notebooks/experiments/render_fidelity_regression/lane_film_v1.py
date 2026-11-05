# %% [markdown]
# # Lane Film V1
#
# Render fidelity regression study, stage `lane_film_v1`. The paired render of request 88 measured how the three RTX lanes differ on twelve still views; this stage renders one continuous camera move over the published JWST scene named by `FILM_STAGE` (JWST v2 by default) in each lane and composes the three into a single film, side by side and frame for frame, so the differences are seen in motion.
#
# The lanes are the path tracer (the reference), RTX Real-Time and RTX Real-Time 2.0. Everything else is held identical: the stage, every camera, the frame size, the sample count, the calibrated exposure, the materials and the device. Protocol `research/studies/render_fidelity_regression/protocols/lane_film_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Camera Path](#3-camera-path)
# - [4. Lane Renders](#4-lane-renders)
# - [5. Frame Comparison](#5-frame-comparison)
# - [6. Film](#6-film)
# - [7. Report & Close-Out](#7-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness every render stage starts from.

# %%
# imports
import json  # sidecar and report parsing
import os  # environment knobs and attempt binding
import platform  # runtime identity for the provenance row
import subprocess  # the encoder and its probe
import sys  # interpreter identity
import time  # wall-clock for the stage and each phase
from concurrent.futures import ThreadPoolExecutor  # film frame composition across the granted CPUs
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # path and comparison figures
import numpy as np  # spline, frame arrays and differences
import pandas as pd  # evidence tables
from IPython.display import Image as ShowImage  # poster frame display
from IPython.display import display  # dataframe display
from PIL import Image, ImageDraw, ImageFont  # film frame composition

import dtlib  # package root for the checkout location
from dtlib import allocation, cache, config, figures, kitcontract, perf, regression, renderstage, report, run, telemetry  # harness

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "lane_film_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# Every lane renders as a container step inside the allocation reported here, on one device.

# %%
# read the granted allocation and the live slice size from the site knobs
GRANTED = allocation.detect()
display(pd.DataFrame([{
    "job_id": GRANTED.job_id or "absent",
    "source": GRANTED.source,
    "shards_granted": GRANTED.shards,
    "slice_mib": GRANTED.slice_mib,
    "budget_mib": GRANTED.budget_mib,
    "cpus": GRANTED.cpus,
    "devices": len(GRANTED.device_uuids),
    "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"),
    "helper_says": allocation.budget_from_helper(),
}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib)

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
# Every tunable this stage uses, resolved from the common pipeline layer and this experiment's layer, then frozen. The lane contract is the one `paired_render_v1` builds, so the render mode is the only declared difference between the panels of the film.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
STAGE_PATH = K("FILM_STAGE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda", config.as_path)
SOURCE_REPORT = K("FILM_SOURCE_REPORT", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/validation_renders/mirror_specular/capture_report.json", config.as_path)
KEYFRAMES = K("FILM_KEYFRAMES", "approach,mirror_face_on,mirror_oblique,three_quarter_upper,sunshield_top", config.as_str_list)
FILM_FPS = K("FILM_FPS", 24, int, units="frames per second")
FILM_SECONDS = K("FILM_SECONDS", 12.0, float, test=K("FILM_SECONDS_TEST", 0.25, float), units="s")
EASE_FRACTION = K("FILM_EASE_FRACTION", 0.15, float, units="fraction")
SPLINE_SAMPLES = K("FILM_SPLINE_SAMPLES", 20000, int, units="samples")
LANE_MODES = K("FILM_LANES", "PathTracing,RaytracedLighting,RealTimePathTracing", config.as_str_list)
FAST_RENDER_MODE = K("FILM_FAST_RENDER_MODE", "RaytracedLighting")
FILM_WIDTH = K("FILM_WIDTH", 1920, int, units="px")
FILM_HEIGHT = K("FILM_HEIGHT", 1080, int, units="px")
FILM_TOTAL_SPP = K("FILM_TOTAL_SPP", 128, int, test=K("FILM_TOTAL_SPP_TEST", 16, int), units="samples")
ANNOTATORS = K("FILM_ANNOTATORS", "rgb,distance_to_camera")
PANEL_WIDTH = K("FILM_PANEL_WIDTH", 1280, int, units="px")
FILM_CRF = K("FILM_CRF", 16, int)
FFMPEG = K("FILM_FFMPEG", "/usr/bin/ffmpeg", config.as_path)
REQUIRED_MIB = K("FILM_REQUIRED_MIB", 7800, int, units="MiB")
TIMEOUT_S = K("FILM_TIMEOUT_S", 7200.0, float, units="s")
STALL_WINDOW_S = K("FILM_STALL_WINDOW_S", 900.0, float, units="s")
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
CACHE_ENABLED = K("CACHE_ENABLED", True, config.as_bool)
FONT_PATH = K("FILM_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", config.as_path)
CONFIG_HASH = K.freeze()
REFERENCE = kitcontract.REFERENCE_RENDERER
FRAMES = int(round(FILM_FPS * FILM_SECONDS))
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} frames={FRAMES} fps={FILM_FPS} lanes={','.join(LANE_MODES)} reference={REFERENCE} spp={FILM_TOTAL_SPP} px={FILM_WIDTH}x{FILM_HEIGHT}")

# %% [markdown]
# ### 2.1 Run Identity & Budget
#
# The run opens its own directory tree under the attempt. The stage asserts its budget before it renders and blocks with the deficit rather than reducing the frame, the sample count or the frame count.

# %%
# open the run and assert the budget one launch at a time needs
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, subdirs=("renders", "film"), resolved_config_yaml=K.to_yaml())
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
BUDGET_OK = bool(GRANTED.in_allocation and GRANTED.device_uuids and GRANTED.budget_mib >= REQUIRED_MIB)
BUDGET_REASON = "" if BUDGET_OK else f"granted {GRANTED.budget_mib} MiB against required {REQUIRED_MIB} MiB with {len(GRANTED.device_uuids)} device(s) in allocation={GRANTED.in_allocation}"
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')} cache_enabled={CACHE_ENABLED}")
print(f"[BUDGET] required_mib={REQUIRED_MIB} granted_mib={GRANTED.budget_mib} slices={GRANTED.shards} ok={BUDGET_OK} reason={BUDGET_REASON or 'none'}")

# %% [markdown]
# ## 3. Camera Path
#
# ### 3.1 Keyframes From The Retained Cameras
#
# The keyframes are cameras of the retained validation set, with the calibrated exposure recorded beside them, so the film passes through views the paired render measured and every frame is exposed as those stills were.

# %%
# read the keyframe cameras and the calibrated exposure from the retained report
SAMPLER.set_phase("path")
SOURCE_PAYLOAD = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
RETAINED = {capture["view"]: capture for capture in SOURCE_PAYLOAD["captures"]}
MISSING = [name for name in KEYFRAMES if name not in RETAINED]
if MISSING:
    raise ValueError(f"keyframes {MISSING} are not views of {SOURCE_REPORT}; it carries {sorted(RETAINED)}")
EXPOSURES = {RETAINED[name]["exposure"]["exposure_time_s"] for name in KEYFRAMES}
if len(EXPOSURES) != 1:
    raise ValueError(f"keyframes carry {len(EXPOSURES)} exposures {sorted(EXPOSURES)}; one calibrated exposure is required so frames do not change exposure mid-shot")
EXPOSURE_TIME_S = float(EXPOSURES.pop())
KEY_POS = np.array([RETAINED[name]["position"] for name in KEYFRAMES], dtype=np.float64)
KEY_LOOK = np.array([RETAINED[name]["look_at"] for name in KEYFRAMES], dtype=np.float64)
KEY_TABLE = pd.DataFrame({"keyframe": KEYFRAMES, "x_m": KEY_POS[:, 0], "y_m": KEY_POS[:, 1], "z_m": KEY_POS[:, 2], "look_x_m": KEY_LOOK[:, 0], "look_y_m": KEY_LOOK[:, 1], "look_z_m": KEY_LOOK[:, 2], "segment_m": np.r_[0.0, np.linalg.norm(np.diff(KEY_POS, axis=0), axis=1)]})
display(KEY_TABLE.round(3))
print(f"[KEYFRAMES] count={len(KEYFRAMES)} chord_m={KEY_TABLE['segment_m'].sum():.2f} exposure_s={EXPOSURE_TIME_S} source={SOURCE_REPORT}")

# %% [markdown]
# ### 3.2 Spline And Speed Profile
#
# A centripetal Catmull-Rom spline passes through every keyframe without the loops a uniform one makes on uneven spacing. It is evaluated densely, measured by path length and resampled into frames under a trapezoidal speed profile, so the camera starts and ends at rest and travels at constant speed between.
#
# #### 3.2.1 Path Helpers
#
# Define the spline and the speed profile the resampling uses.

# %%
# define the centripetal Catmull-Rom spline and the trapezoidal speed profile


def catmull_rom(points: np.ndarray, samples: int, alpha: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a centripetal Catmull-Rom spline through the points and return the samples with their segment parameter."""
    padded = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    segments = len(points) - 1
    per_segment = max(2, samples // segments)
    out, params = [], []
    for k in range(segments):
        p0, p1, p2, p3 = padded[k:k + 4]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** alpha
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** alpha
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** alpha
        t = np.linspace(t1, t2, per_segment, endpoint=(k == segments - 1))[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
        params.append(k + (t[:, 0] - t1) / (t2 - t1))
    return np.vstack(out), np.concatenate(params)


def speed_profile(fraction: np.ndarray, ease: float) -> np.ndarray:
    """Share of the path covered at each share of the film under a trapezoidal speed profile."""
    v = 1.0 / (1.0 - ease)
    head = 0.5 * v * fraction ** 2 / ease
    body = 0.5 * v * ease + v * (fraction - ease)
    tail = 1.0 - 0.5 * v * (1.0 - fraction) ** 2 / ease
    return np.where(fraction < ease, head, np.where(fraction > 1.0 - ease, tail, body))


report.defined("PATH HELPERS", functions="catmull_rom,speed_profile", alpha=0.5, ease_fraction=EASE_FRACTION)

# %% [markdown]
# #### 3.2.2 Resample By Length
#
# Evaluate the spline densely, resample it into frames by path length under the speed profile, and check that it passes every keyframe.

# %%
# build the path, resample it by length under the speed profile, and check that it passes the keyframes
print(f"[PATH start] keyframes={len(KEYFRAMES)} spline_samples={SPLINE_SAMPLES} frames={FRAMES} fps={FILM_FPS} ease_fraction={EASE_FRACTION}")
DENSE_POS, DENSE_PARAM = catmull_rom(KEY_POS, SPLINE_SAMPLES)
DENSE_LOOK, _ = catmull_rom(KEY_LOOK, SPLINE_SAMPLES)
ARC = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(DENSE_POS, axis=0), axis=1))]
TARGET_S = speed_profile(np.linspace(0.0, 1.0, FRAMES), EASE_FRACTION) * ARC[-1] if FRAMES > 1 else np.zeros(1)
INDEX = np.clip(np.searchsorted(ARC, TARGET_S), 0, len(ARC) - 1)
PATH_POS, PATH_LOOK = DENSE_POS[INDEX], DENSE_LOOK[INDEX]
STEPS_M = np.linalg.norm(np.diff(PATH_POS, axis=0), axis=1) if FRAMES > 1 else np.zeros(1)
KEY_NEAREST_M = np.array([np.linalg.norm(PATH_POS - key, axis=1).min() for key in KEY_POS])
KEY_ON_SPLINE_M = np.array([np.linalg.norm(DENSE_POS - key, axis=1).min() for key in KEY_POS])
CAMERA_PATH = pd.DataFrame({"frame": np.arange(FRAMES), "time_s": np.arange(FRAMES) / FILM_FPS, "x_m": PATH_POS[:, 0], "y_m": PATH_POS[:, 1], "z_m": PATH_POS[:, 2], "look_x_m": PATH_LOOK[:, 0], "look_y_m": PATH_LOOK[:, 1], "look_z_m": PATH_LOOK[:, 2], "segment": DENSE_PARAM[INDEX]})
VIEWS = [{"name": f"film_{i:04d}", "position": [float(v) for v in PATH_POS[i]], "look_at": [float(v) for v in PATH_LOOK[i]], "exposure_time_s": EXPOSURE_TIME_S} for i in range(FRAMES)]
print(f"[PATH] frames={FRAMES} length_m={ARC[-1]:.2f} step_m_max={STEPS_M.max():.3f} step_m_median={np.median(STEPS_M):.3f} keyframe_on_spline_m_max={KEY_ON_SPLINE_M.max():.2e} keyframe_to_nearest_frame_m={np.round(KEY_NEAREST_M, 3).tolist()}")

# %% [markdown]
# ### 3.3 The Path, Seen
#
# The camera path from above and from the side, with the keyframes marked and the look-at points drawn.

# %%
# plot the path in plan and elevation with its keyframes and look-at points
print(f"[FIGURE path start] frames={FRAMES} keyframes={len(KEYFRAMES)} extent_m={np.ptp(PATH_POS, axis=0).round(2).tolist()}")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for axis, (i, j, xlabel, ylabel) in zip(axes, ((0, 1, "x, m", "y, m"), (0, 2, "x, m", "z, m")), strict=True):
    axis.plot(PATH_POS[:, i], PATH_POS[:, j], color="#76b900", lw=2, label="camera path")
    axis.plot(PATH_LOOK[:, i], PATH_LOOK[:, j], color="#999999", lw=1, ls="--", label="look-at point")
    axis.scatter(KEY_POS[:, i], KEY_POS[:, j], color="#e06666", zorder=3, label="keyframes")
    for name, point in zip(KEYFRAMES, KEY_POS, strict=True):
        axis.annotate(name, (point[i], point[j]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(alpha=0.3)
axes[0].set_title("Camera path, plan view")
axes[1].set_title("Camera path, elevation")
axes[0].legend(fontsize=8, loc="best")
fig.tight_layout()
FIGURE_PATH = figures.publish(fig, RUN.dir("figures") / "camera_path.png", subject="the film's camera path through the retained keyframe cameras, in plan and elevation", sidecar={"keyframes": KEY_TABLE.to_dict(orient="records"), "frames": FRAMES, "fps": FILM_FPS, "length_m": float(ARC[-1]), "ease_fraction": EASE_FRACTION})
PATH_CSV = RUN.dir("reports") / "camera_path.csv"
CAMERA_PATH.to_csv(PATH_CSV, index=False)
RUN.register(PATH_CSV, role="report")
print(f"[FIGURE path] path={FIGURE_PATH} csv={PATH_CSV} sha256={run.sha256_file(PATH_CSV)[:16]}")

# %% [markdown]
# ## 4. Lane Renders
#
# ### 4.1 Every Lane, Same Everything Else
#
# Each lane renders every frame of the path in order, one launch at a time, at the same frame size, sample count, exposure and device. The captures carry the RGB buffer the film shows and the distance buffer the exposure probe masks its subject with. Each lane launches under the capture name the paired render gave it, so it reuses that lane's shader cache instead of recompiling.

# %%
# render the path through every lane
SAMPLER.set_phase("render")
LANES = {("reference" if mode == REFERENCE else "fast" if mode == FAST_RENDER_MODE else f"compare_{mode.lower()}"): mode for mode in LANE_MODES}
LANE_RESULTS = {}
if not BUDGET_OK:
    report.blocked("LANE RENDERS", BUDGET_REASON, required_mib=REQUIRED_MIB, granted_mib=GRANTED.budget_mib)
else:
    for index, (lane, mode) in enumerate(LANES.items(), start=1):
        stage = report.start(f"CAPTURE {lane}", mode=mode, px=f"{FILM_WIDTH}x{FILM_HEIGHT}", frames=len(VIEWS), total_spp=FILM_TOTAL_SPP, stall_window_s=STALL_WINDOW_S)
        stage.step(lane=f"{index}/{len(LANES)}", mode=mode)
        result = renderstage.capture(
            name=lane,
            render_category="controlled_variation",
            stage_path=STAGE_PATH,
            views=VIEWS,
            out_dir=RUN.dir("renders") / lane,
            log_path=ATTEMPT_ROOT / "logs" / f"capture_{lane}.log",
            width=FILM_WIDTH,
            height=FILM_HEIGHT,
            total_spp=FILM_TOTAL_SPP,
            knobs=K.values(),
            exposure_mode="fixed",
            exposure_time_s=EXPOSURE_TIME_S,
            annotators=ANNOTATORS,
            require_semantic_classes=0,
            max_unlabelled_fraction=1.0,
            renderer=mode,
            fast_render_mode=FAST_RENDER_MODE,
            timeout_s=TIMEOUT_S,
            cache=CACHE,
        )
        LANE_RESULTS[lane] = result
        stage.done(result.status, mode=mode, frames=result.report.get("views", 0), elapsed_s=round(result.elapsed_s, 1), reason=result.reason or "none")
LANES_OK = bool(LANE_RESULTS) and len(LANE_RESULTS) == len(LANES) and all(result.ok for result in LANE_RESULTS.values())
print(f"[LANES] rendered={[lane for lane, res in LANE_RESULTS.items() if res.ok]} failed={[lane for lane, res in LANE_RESULTS.items() if not res.ok]} expected={list(LANES)} ok={LANES_OK}")

# %% [markdown]
# ### 4.2 What Each Lane Rendered
#
# The frame count, the renderer every sidecar records, the per-frame costs and the device census of each lane. A lane's costs compare with another's only when no other process shared the card beside it.

# %%
# tabulate each lane's frames, recorded renderer, cost and census
KERNEL_PID = os.getpid()
LANE_ROWS = []
table_stage = report.start("LANE TABLE", lanes=len(LANE_RESULTS), kernel_pid=KERNEL_PID)
for lane, result in report.track(table_stage, LANE_RESULTS.items(), total=len(LANE_RESULTS)):
    captures = result.report.get("captures", []) if result.ok else []
    readings = [c.get("device_memory") or {} for c in captures]
    readings = [r for r in readings if r.get("measured")]
    own = {e["pid"] for r in readings for e in r.get("processes", []) if r.get("attribution") == "pid" and abs(e["used_mib"] - float(r.get("process_mib") or -1)) < 1e-6}
    listed = {e["pid"] for r in readings for e in r.get("processes", [])}
    renderers = sorted({c.get("renderer", "absent") for c in captures})
    LANE_ROWS.append({
        "lane": lane,
        "mode": LANES[lane],
        "status": result.status,
        "frames": len(captures),
        "renderers_recorded": ",".join(renderers),
        "median_render_s": round(float(np.median([c["timing"]["render_s"] for c in captures])), 4) if captures else None,
        "median_frame_s": round(float(np.median([c["timing"]["view_total_s"] for c in captures])), 4) if captures else None,
        "lane_elapsed_s": round(result.elapsed_s, 1),
        "peak_process_mib": (result.report.get("memory_peak") or {}).get("peak_process_mib"),
        "foreign_pids": sorted(listed - own - {KERNEL_PID}),
    })
table_stage.done("MEASURED", rows=len(LANE_ROWS))
LANE_TABLE = pd.DataFrame(LANE_ROWS)
display(LANE_TABLE if not LANE_TABLE.empty else pd.DataFrame([{"lane": "none", "reason": BUDGET_REASON or "no lane rendered"}]))
for row in LANE_ROWS:
    print(f"[LANE] {row['lane']} mode={row['mode']} status={row['status']} frames={row['frames']} renderers={row['renderers_recorded']} render_s={row['median_render_s']} frame_s={row['median_frame_s']} elapsed_s={row['lane_elapsed_s']} peak_mib={row['peak_process_mib']} foreign={row['foreign_pids'] or 'none'}")

# %% [markdown]
# ## 5. Frame Comparison
#
# ### 5.1 Each Fast Lane Against The Path Tracer, Frame By Frame
#
# The difference is taken over the three colour channels with alpha premultiplied, as `dtlib.regression` defines it for G1-18, in eight-bit levels, on the device when the kernel sees one.

# %%
# compare every frame of each fast lane with the same frame of the path tracer
SAMPLER.set_phase("compare")
try:
    import cupy as xp  # device arrays for the per-pixel difference
    xp.cuda.runtime.getDeviceCount()
    BACKEND = f"cupy {xp.__version__}"
except Exception as error:  # noqa: BLE001 - the backend actually used is recorded, never assumed
    xp = np
    BACKEND = f"numpy ({type(error).__name__})"
FRAME_ROWS = []
if LANES_OK:
    captures = {lane: result.report["captures"] for lane, result in LANE_RESULTS.items()}
    compare_stage = report.start("COMPARE FRAMES", frames=FRAMES, lanes=len(LANES) - 1, backend=BACKEND)
    for i in report.track(compare_stage, range(FRAMES), total=FRAMES, every=max(1, FRAMES // 12)):
        reference = captures["reference"][i]
        reference_rgb = xp.rint(regression.flatten(xp.asarray(np.load(LANE_RESULTS["reference"].out_dir / reference["buffers"]["rgb"]["path"])), xp=xp).astype(xp.float64) * 255.0)
        row = {"frame": i, "time_s": i / FILM_FPS, "reference_render_s": reference["timing"]["render_s"], "reference_frame_s": reference["timing"]["view_total_s"]}
        for lane in LANES:
            if lane == "reference":
                continue
            capture = captures[lane][i]
            rgb = xp.rint(regression.flatten(xp.asarray(np.load(LANE_RESULTS[lane].out_dir / capture["buffers"]["rgb"]["path"])), xp=xp).astype(xp.float64) * 255.0)
            delta = xp.abs(rgb - reference_rgb)
            row[f"{lane}_mean_abs_difference"] = float(delta.mean())
            row[f"{lane}_changed_fraction"] = float((delta.max(axis=-1) > 0).mean())
            row[f"{lane}_render_s"] = capture["timing"]["render_s"]
            row[f"{lane}_frame_s"] = capture["timing"]["view_total_s"]
        FRAME_ROWS.append(row)
    compare_stage.done("MEASURED", rows=len(FRAME_ROWS), backend=BACKEND)
else:
    report.blocked("FRAME COMPARISON", "not every lane rendered", lanes=len(LANE_RESULTS), expected=len(LANES))
FRAME_TABLE = pd.DataFrame(FRAME_ROWS)
display(FRAME_TABLE.describe().T.round(3) if not FRAME_TABLE.empty else pd.DataFrame([{"frame": "none"}]))
print(f"[FRAMES] rows={len(FRAME_TABLE)} backend={BACKEND} " + " ".join(f"{lane}_diff_median={FRAME_TABLE[f'{lane}_mean_abs_difference'].median():.2f} max={FRAME_TABLE[f'{lane}_mean_abs_difference'].max():.2f}" for lane in LANES if lane != "reference" and not FRAME_TABLE.empty))

# %% [markdown]
# ### 5.2 The Difference Along The Path
#
# How far each fast lane sits from the path tracer at every moment of the shot, beside what each frame cost.

# %%
# plot per-frame difference and renderer time along the film
print(f"[FIGURE difference start] rows={len(FRAME_TABLE)} lanes={list(LANES)} keyframes={len(KEYFRAMES)}")
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
if not FRAME_TABLE.empty:
    for lane, mode in LANES.items():
        if lane != "reference":
            axes[0].plot(FRAME_TABLE["time_s"], FRAME_TABLE[f"{lane}_mean_abs_difference"], lw=1.5, label=f"{mode} against {REFERENCE}")
            axes[1].plot(FRAME_TABLE["time_s"], FRAME_TABLE[f"{lane}_render_s"], lw=1.2, label=mode)
    axes[1].plot(FRAME_TABLE["time_s"], FRAME_TABLE["reference_render_s"], lw=1.2, label=REFERENCE)
    for key, nearest in zip(KEYFRAMES, [int(np.argmin(np.linalg.norm(PATH_POS - k, axis=1))) for k in KEY_POS], strict=True):
        for axis in axes:
            axis.axvline(nearest / FILM_FPS, color="#cccccc", lw=0.8)
        axes[0].annotate(key, (nearest / FILM_FPS, axes[0].get_ylim()[1]), fontsize=7, rotation=90, va="top", ha="right")
axes[0].set_ylabel("mean absolute difference, of 255")
axes[0].set_title("Difference from the path tracer along the camera move")
axes[1].set_ylabel("renderer time per frame, s")
axes[1].set_yscale("log")
axes[1].set_xlabel("film time, s")
for axis in axes:
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, loc="best")
fig.tight_layout()
FIGURE_DIFF = figures.publish(fig, RUN.dir("figures") / "frame_difference.png", subject="per-frame difference of each fast lane from the path tracer and per-frame renderer time of every lane along the film's camera move", sidecar={"frames": FRAME_TABLE.to_dict(orient="records"), "lanes": LANES, "backend": BACKEND})
FRAMES_CSV = RUN.dir("reports") / "frame_lanes.csv"
FRAME_TABLE.to_csv(FRAMES_CSV, index=False)
RUN.register(FRAMES_CSV, role="report")
print(f"[FIGURE difference] path={FIGURE_DIFF} csv={FRAMES_CSV} rows={len(FRAME_TABLE)}")

# %% [markdown]
# ## 6. Film
#
# ### 6.1 Compose Every Frame
#
# Each film frame sets the three lanes side by side at the same moment of the move, left to right in the configured order, each labelled with its render mode and that frame's renderer time and difference from the path tracer.

# %%
# compose the side-by-side film frames across the granted CPUs
SAMPLER.set_phase("film")
DISPLAY_NAMES = {"PathTracing": "Path tracer (reference)", "RaytracedLighting": "RTX Real-Time", "RealTimePathTracing": "RTX Real-Time 2.0"}
PANEL_HEIGHT = int(round(PANEL_WIDTH * FILM_HEIGHT / FILM_WIDTH / 2) * 2)
TITLE_PX, LABEL_PX, STRIP_PX = 56, 48, 44
FILM_W = PANEL_WIDTH * len(LANES)
FILM_H = TITLE_PX + LABEL_PX + PANEL_HEIGHT + STRIP_PX
FRAME_DIR = RUN.dir("film") / "frames"
FRAME_DIR.mkdir(parents=True, exist_ok=True)
FONTS = {size: ImageFont.truetype(str(FONT_PATH), size) for size in (22, 24, 28)}
TITLE = f"{STAGE_PATH.stem}, one camera move rendered in {len(LANES)} RTX modes: same scene, cameras, exposure and {FILM_TOTAL_SPP} samples per pixel"


def compose(i: int) -> Path:
    """Compose film frame i from the three lanes' renders of that frame."""
    canvas = Image.new("RGB", (FILM_W, FILM_H), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), TITLE, fill=(240, 240, 240), font=FONTS[24])
    stamp = f"t {i / FILM_FPS:5.2f} s   frame {i + 1:03d}/{FRAMES}"
    draw.text((FILM_W - 16 - draw.textlength(stamp, font=FONTS[24]), 14), stamp, fill=(200, 200, 200), font=FONTS[24])
    row = FRAME_ROWS[i]
    for column, (lane, mode) in enumerate(LANES.items()):
        capture = LANE_RESULTS[lane].report["captures"][i]
        panel = Image.open(LANE_RESULTS[lane].out_dir / capture["buffers"]["rgb"]["png"]).convert("RGB").resize((PANEL_WIDTH, PANEL_HEIGHT), Image.LANCZOS)
        x = column * PANEL_WIDTH
        canvas.paste(panel, (x, TITLE_PX + LABEL_PX))
        draw.text((x + 14, TITLE_PX + 8), f"{DISPLAY_NAMES.get(mode, mode)}  ({mode})", fill=(118, 185, 0), font=FONTS[28])
        cost = f"renderer {capture['timing']['render_s']:.2f} s, frame {capture['timing']['view_total_s']:.2f} s"
        detail = "the reference" if lane == "reference" else f"differs from the path tracer by {row[f'{lane}_mean_abs_difference']:.1f} of 255"
        draw.text((x + 14, TITLE_PX + LABEL_PX + PANEL_HEIGHT + 10), f"{cost}; {detail}", fill=(220, 220, 220), font=FONTS[22])
        if column:
            draw.line([(x, TITLE_PX), (x, FILM_H)], fill=(58, 58, 58), width=2)
    out = FRAME_DIR / f"frame_{i:04d}.png"
    canvas.save(out, compress_level=3)
    return out


FILM_FRAMES = []
if LANES_OK and len(FRAME_ROWS) == FRAMES:
    workers = max(1, GRANTED.cpus or os.cpu_count() or 1)
    compose_stage = report.start("COMPOSE FILM", frames=FRAMES, px=f"{FILM_W}x{FILM_H}", workers=workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        FILM_FRAMES = list(report.track(compose_stage, pool.map(compose, range(FRAMES)), total=FRAMES, every=max(1, FRAMES // 12)))
    compose_stage.done("MEASURED", frames=len(FILM_FRAMES), dir=str(FRAME_DIR))
else:
    report.blocked("COMPOSE FILM", "not every lane rendered and compared", lanes=len(LANE_RESULTS), frames=len(FRAME_ROWS))
print(f"[COMPOSE] frames={len(FILM_FRAMES)} px={FILM_W}x{FILM_H} panel={PANEL_WIDTH}x{PANEL_HEIGHT} dir={FRAME_DIR}")

# %% [markdown]
# ### 6.2 Encode And Verify
#
# The frames are encoded with x264 at the configured constant-rate factor and decoded back, so the film's frame count and rate are read from the file rather than assumed.

# %%
# encode the film, decode it back, and write its sidecar
FILM_PATH = RUN.dir("film") / "lane_film.mp4"
FFPROBE = FFMPEG.with_name("ffprobe")
FILM_PROBE = {}
if FILM_FRAMES:
    encode_stage = report.start("ENCODE FILM", frames=len(FILM_FRAMES), fps=FILM_FPS, crf=FILM_CRF, encoder=str(FFMPEG))
    temporary = FILM_PATH.with_suffix(".tmp.mp4")
    command = [str(FFMPEG), "-y", "-loglevel", "error", "-framerate", str(FILM_FPS), "-i", str(FRAME_DIR / "frame_%04d.png"), "-c:v", "libx264", "-preset", "slow", "-crf", str(FILM_CRF), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    encoded = subprocess.run(command, capture_output=True, text=True, check=False)
    if encoded.returncode:
        raise RuntimeError(f"ffmpeg exited {encoded.returncode}: {encoded.stderr[-2000:]}")
    temporary.replace(FILM_PATH)
    probe = subprocess.run([str(FFPROBE), "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt", "-of", "json", str(FILM_PATH)], capture_output=True, text=True, check=True)
    FILM_PROBE = json.loads(probe.stdout)["streams"][0]
    encode_stage.done("MEASURED", bytes=FILM_PATH.stat().st_size, decoded_frames=FILM_PROBE.get("nb_read_frames"), rate=FILM_PROBE.get("r_frame_rate"))
FFMPEG_VERSION = subprocess.run([str(FFMPEG), "-version"], capture_output=True, text=True, check=False).stdout.splitlines()[0] if FFMPEG.is_file() else "absent"
FILM_SIDECAR = {
    "schema": "dt-lane-film-v1",
    "run": RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "scene": str(STAGE_PATH),
    "camera_path": {"csv": str(PATH_CSV), "sha256": run.sha256_file(PATH_CSV), "keyframes": KEYFRAMES, "keyframe_source": str(SOURCE_REPORT), "frames": FRAMES, "fps": FILM_FPS, "length_m": float(ARC[-1]), "ease_fraction": EASE_FRACTION},
    "renderer": {"lanes": LANES, "reference": REFERENCE, "fast_render_mode_declared": FAST_RENDER_MODE, "width": FILM_WIDTH, "height": FILM_HEIGHT, "total_spp": FILM_TOTAL_SPP, "exposure_time_s": EXPOSURE_TIME_S, "exposure": "fixed at the retained calibrated time", "denoiser": RENDER_DENOISER, "container": os.environ.get("DT_CONTAINER_IMAGE", "")},
    "lane_reports": {lane: {"path": str(result.report_path), "sha256": run.sha256_file(result.report_path)} for lane, result in LANE_RESULTS.items() if result.ok},
    "film": {"path": str(FILM_PATH), "bytes": FILM_PATH.stat().st_size if FILM_PATH.is_file() else 0, "sha256": run.sha256_file(FILM_PATH) if FILM_PATH.is_file() else "", "px": [FILM_W, FILM_H], "panel_px": [PANEL_WIDTH, PANEL_HEIGHT], "codec": "libx264", "crf": FILM_CRF, "pix_fmt": "yuv420p", "decoded": FILM_PROBE, "encoder": FFMPEG_VERSION},
    "frame_table": {"csv": str(FRAMES_CSV), "sha256": run.sha256_file(FRAMES_CSV)},
    "job_id": os.environ.get("SLURM_JOB_ID", "absent"),
}
SIDECAR_PATH = RUN.write_json(RUN.dir("film") / "lane_film.sidecar.json", FILM_SIDECAR, role="report")
if FILM_PATH.is_file():
    RUN.register(FILM_PATH, role="output")
print(f"[FILM] path={FILM_PATH} bytes={FILM_SIDECAR['film']['bytes']:,} sha256={FILM_SIDECAR['film']['sha256'][:16]} decoded_frames={FILM_PROBE.get('nb_read_frames')} rate={FILM_PROBE.get('r_frame_rate')} codec={FILM_PROBE.get('codec_name')} px={FILM_PROBE.get('width')}x{FILM_PROBE.get('height')} sidecar={SIDECAR_PATH}")

# %% [markdown]
# ### 6.3 Frames From The Film
#
# Three moments of the shot at reduced size: the start, the frame where RTX Real-Time differs most from the path tracer, and the end.

# %%
# show three composed frames and keep the largest-difference frame as the poster
POSTER_PATH = RUN.dir("film") / "lane_film_poster.png"
if FILM_FRAMES:
    worst = int(FRAME_TABLE["fast_mean_abs_difference"].idxmax()) if "fast_mean_abs_difference" in FRAME_TABLE else FRAMES // 2
    picks = sorted({0, worst, FRAMES - 1})
    Image.open(FILM_FRAMES[worst]).save(POSTER_PATH)
    RUN.register(POSTER_PATH, role="output")
    strip = Image.new("RGB", (FILM_W // 2, (FILM_H // 2) * len(picks)))
    preview_stage = report.start("PREVIEW STRIP", frames=len(picks), px=f"{FILM_W // 2}x{(FILM_H // 2) * len(picks)}")
    for row, i in report.track(preview_stage, list(enumerate(picks)), total=len(picks)):
        strip.paste(Image.open(FILM_FRAMES[i]).resize((FILM_W // 2, FILM_H // 2), Image.LANCZOS), (0, row * (FILM_H // 2)))
    preview = RUN.dir("film") / "lane_film_preview.jpg"
    strip.save(preview, quality=88)
    preview_stage.done("MEASURED", frames=len(picks), path=str(preview))
    display(ShowImage(filename=str(preview), width=1100))
    print(f"[PREVIEW] frames={picks} poster={POSTER_PATH} worst_fast_frame={worst} preview={preview}")
else:
    print("[PREVIEW] no film frames to show")

# %% [markdown]
# ## 7. Report & Close-Out
#
# ### 7.1 Acceptance
#
# The protocol's four criteria, each computed from this run's own records.

# %%
# evaluate the acceptance criteria
max_step = float(STEPS_M.max()) if FRAMES > 1 else 0.0
ACCEPTANCE = pd.DataFrame([
    {"id": "LF-01", "criterion": "every lane renders every frame", "detected": str({row["lane"]: row["frames"] for row in LANE_ROWS}), "required": f"{FRAMES} per lane", "passed": LANES_OK and all(row["frames"] == FRAMES for row in LANE_ROWS)},
    {"id": "LF-02", "criterion": "each lane's sidecars record the lane requested", "detected": str({row["lane"]: row["renderers_recorded"] for row in LANE_ROWS}), "required": str(LANES), "passed": LANES_OK and all(row["renderers_recorded"] == row["mode"] for row in LANE_ROWS)},
    {"id": "LF-03", "criterion": "every keyframe within one frame's travel of the path", "detected": f"{KEY_NEAREST_M.max():.3f} m", "required": f"<= {max_step:.3f} m", "passed": bool(KEY_NEAREST_M.max() <= max_step + 1e-9)},
    {"id": "LF-04", "criterion": "the film decodes to the planned frames and rate", "detected": f"{FILM_PROBE.get('nb_read_frames')} at {FILM_PROBE.get('r_frame_rate')}", "required": f"{FRAMES} at {FILM_FPS}/1", "passed": bool(FILM_PROBE) and int(FILM_PROBE.get("nb_read_frames", -1)) == FRAMES and FILM_PROBE.get("r_frame_rate") == f"{FILM_FPS}/1"},
])
display(ACCEPTANCE)
ACCEPTANCE_PATH = RUN.dir("reports") / "acceptance.csv"
ACCEPTANCE.to_csv(ACCEPTANCE_PATH, index=False)
RUN.register(ACCEPTANCE_PATH, role="report")
print(f"[ACCEPTANCE] passed={int(ACCEPTANCE['passed'].sum())}/{len(ACCEPTANCE)} " + " ".join(f"{r.id}={'pass' if r.passed else 'FAIL'}" for r in ACCEPTANCE.itertuples()))

# %% [markdown]
# ### 7.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this stage", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 7.3 Close-Out
#
# What the stage produced and where the film and its evidence live.

# %%
# close the run with the film and the artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "frames": FRAMES,
    "fps": FILM_FPS,
    "lanes_expected": len(LANES),
    "lanes_rendered": len([lane for lane, result in LANE_RESULTS.items() if result.ok]),
    "lanes": LANES,
    "acceptance_passed": int(ACCEPTANCE["passed"].sum()),
    "acceptance_total": len(ACCEPTANCE),
    "median_difference": {lane: round(float(FRAME_TABLE[f"{lane}_mean_abs_difference"].median()), 3) for lane in LANES if lane != "reference" and not FRAME_TABLE.empty},
    "median_render_s": {row["lane"]: row["median_render_s"] for row in LANE_ROWS},
    "lanes_beside_another_process": sorted(row["lane"] for row in LANE_ROWS if row["foreign_pids"]),
    "film": str(FILM_PATH),
    "film_sha256": FILM_SIDECAR["film"]["sha256"],
    "poster": str(POSTER_PATH),
    "sidecar": str(SIDECAR_PATH),
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent",
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE] lanes={SUMMARY['lanes_rendered']}/{SUMMARY['lanes_expected']} frames={FRAMES} acceptance={SUMMARY['acceptance_passed']}/{SUMMARY['acceptance_total']} median_difference={SUMMARY['median_difference']} median_render_s={SUMMARY['median_render_s']}")
print(f"[CLOSE artifacts] film={FILM_PATH} poster={POSTER_PATH} sidecar={SIDECAR_PATH} path={PATH_CSV} frames={FRAMES_CSV} figures={FIGURE_PATH},{FIGURE_DIFF},{FIGURE_COMPUTE} summary={SUMMARY_PATH}")
print(f"[{EXPERIMENT} done] status=MEASURED green={SUMMARY['acceptance_passed'] == SUMMARY['acceptance_total']} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
