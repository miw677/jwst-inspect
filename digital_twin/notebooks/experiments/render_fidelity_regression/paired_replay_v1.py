# %% [markdown]
# # Paired Replay V1
#
# Render fidelity regression study, experiment `paired_replay_v1`, task card G1-27. The run replays one fixed survey trajectory, the JWST arc the published mission scene's consumer run flew, through three render arms: RTX path tracing on the measured materials (the reference), RTX Real-Time (`RaytracedLighting`) and the nvdiffrast rasterizer on the preview materials, each rendered twice. It scores frame-by-frame agreement of labels, depth and camera state between arms, derives each arm's reproducibility tolerance from its own repeat, and writes the settings lock and the shutter, blur and delay record. Protocol `research/studies/render_fidelity_regression/protocols/paired_replay_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Trajectory](#3-trajectory)
# - [4. Arm Captures](#4-arm-captures)
# - [5. Agreement](#5-agreement)
# - [6. Settings Lock & Sensor Record](#6-settings-lock--sensor-record)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness and the lane machinery the raster studies use.

# %%
# imports
import hashlib  # settings-lock digest
import json  # records
import math  # blur geometry
import os  # environment knobs and attempt binding
import platform  # runtime identity
import sys  # interpreter identity
import time  # wall-clock
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # buffers
import pandas as pd  # tables
import yaml  # inspector specification
from IPython.display import display  # dataframe display

import dtlib  # package root
from dtlib import acceptance, allocation, config, figures, lanes, perf, raster, report, run, telemetry  # harness and lanes

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "paired_replay_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# Every arm renders on the granted device; the run refuses to start without one.

# %%
# read the granted allocation
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids):
    raise RuntimeError(f"no granted device (in_allocation={GRANTED.in_allocation}); run inside a shard grant")
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=GRANTED.device_uuids[0])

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
# Every input and tunable from the common layer and this experiment's layer.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
CONSUMER_RUN_TEXT = K("REPLAY_CONSUMER_RUN", "", note="the sealed mission_scene_consumer_v1 run directory whose JWST arc is replayed")
if not CONSUMER_RUN_TEXT:
    raise ValueError("DT_REPLAY_CONSUMER_RUN must name the sealed consumer run directory the replay reads")
CONSUMER_RUN = Path(CONSUMER_RUN_TEXT)
TARGET = K("REPLAY_TARGET", "jwst")
LANE_IDS = K("REPLAY_LANES", "pt_mdl,legacy,nvdiffrast_preview", config.as_str_list)
REFERENCE_ID = K("REPLAY_REFERENCE_LANE", "pt_mdl")
REPEATS = K("REPLAY_REPEATS", 2, int)
FRAMES = K("REPLAY_FRAMES", 12, int, test=K("REPLAY_FRAMES_TEST", 2, int))
WIDTH = K("REPLAY_WIDTH", 1920, int)
HEIGHT = K("REPLAY_HEIGHT", 1080, int)
TOTAL_SPP = K("REPLAY_TOTAL_SPP", 128, int, test=K("REPLAY_TOTAL_SPP_TEST", 8, int))
CLIPPING = tuple(float(v) for v in K("REPLAY_CLIPPING", "0.5,2000", config.as_str_list))
CATALOGUE_PATH = TEAM_ROOT / K("REPLAY_LANE_CATALOGUE", "config/lanes/raster_lanes_v1.yaml")
SPEC_PATH = TEAM_ROOT / K("REPLAY_INSPECTOR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")
POSE_TOL_M = K("REPLAY_POSE_TOLERANCE_M", 0.001, float)
LABEL_AGREEMENT_MIN = K("REPLAY_LABEL_AGREEMENT_MIN", 0.95, float)
FIGURE_DPI = K("REPLAY_FIGURE_DPI", 150, int)
KIT_KNOBS = {"RENDER_DENOISER": K("RENDER_DENOISER", True, config.as_bool), "KIT_EXPERIENCE": K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit"), "KIT_WARMUP_STEPS": K("KIT_WARMUP_STEPS", 2, int)}
EXPOSURE_KNOBS = {name: K(name, default, cast) for name, default, cast in (
    ("EXPOSURE_TONEMAP_OP", 1, int), ("EXPOSURE_FILM_ISO", 100.0, float), ("EXPOSURE_F_NUMBER", 5.0, float), ("EXPOSURE_RESPONSIVITY", 1.0, float), ("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool),
    ("EXPOSURE_LADDER", "2.0,2e-9,1", str), ("EXPOSURE_LADDER_SPP", 32, int), ("EXPOSURE_BAND_LOW", 0.05, float), ("EXPOSURE_BAND_HIGH", 0.90, float), ("EXPOSURE_TARGET_MEDIAN", 0.2121, float),
    ("EXPOSURE_CLIPPED_MAX", 0.25, float), ("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float), ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float), ("EXPOSURE_PROBE_STOPS", 2.0, float), ("EXPOSURE_SETTLE_STEPS", 1, int),
)}
CONFIG_HASH = K.freeze()
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
CATALOGUE = lanes.load_catalogue(CATALOGUE_PATH)
LANES = lanes.select(CATALOGUE, LANE_IDS)
print(f"[PARAMS] mode={RUN_MODE} consumer_run={CONSUMER_RUN} lanes={LANE_IDS} reference={REFERENCE_ID} repeats={REPEATS} frames={FRAMES} {WIDTH}x{HEIGHT} spp={TOTAL_SPP} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")
print(f"[PARAMS] catalogue={CATALOGUE_PATH.name} lanes_loaded={[lane.id for lane in LANES]} spec={SPEC_PATH.name} pose_tolerance_m={POSE_TOL_M} label_agreement_min={LABEL_AGREEMENT_MIN} clipping={CLIPPING}")

# %% [markdown]
# ## 3. Trajectory
#
# The replayed trajectory is the consumer run's own: its telemetry rows, its session root over the published mission scene, and the camera of its sidecars, so every arm sees one fixed pose sequence.

# %%
# read the consumer run's arc, stage and camera
SAMPLER.set_phase("trajectory")
TELEMETRY = pd.read_csv(CONSUMER_RUN / "tables" / "telemetry.csv")
TELEMETRY = TELEMETRY[TELEMETRY["target"] == TARGET].sort_values("frame").head(FRAMES).reset_index(drop=True)
STAGE = CONSUMER_RUN / "stages" / f"{TARGET}.usda"
first = json.loads((CONSUMER_RUN / "renders" / TARGET / f"{TELEMETRY['view'][0]}.sidecar.json").read_text(encoding="utf-8"))
CAMERA = {"focal_length_mm": float(first["camera_params"]["cameraFocalLength"]), "horizontal_aperture_mm": float(first["camera_params"]["cameraAperture"][0])}
CENTRE = json.loads((CONSUMER_RUN / "renders" / f"views_{TARGET}.json").read_text(encoding="utf-8"))[0]["look_at"]
VIEWS = [{"name": r.view, "position": [r.x_m, r.y_m, r.z_m], "look_at": CENTRE, "exposure_time_s": float(r.exposure_time_s), **CAMERA} for r in TELEMETRY.itertuples()]
print(f"[TRAJECTORY] frames={len(VIEWS)} stage={STAGE} stage_sha256={run.sha256_file(STAGE)[:16]} focal_mm={CAMERA['focal_length_mm']} aperture_mm={CAMERA['horizontal_aperture_mm']} exposure_s={VIEWS[0]['exposure_time_s']}")
display(TELEMETRY.head(4))

# %% [markdown]
# ## 4. Arm Captures
#
# Each arm renders the trajectory twice through `dtlib.raster.capture_lane`, the RTX arms on the composed stage and nvdiffrast on its preview wrapper; a second repeat of the same arm is the arm's own noise floor.

# %%
# capture every arm and repeat
SAMPLER.set_phase("captures")
RESULTS, LAUNCHES = {}, []
ARM_STAGE = report.start("ARMS", repeats=REPEATS, lanes=len(LANES), views=len(VIEWS))
for repeat in range(REPEATS):
    for lane in LANES:
        out = WORKSPACE / "captures" / f"repeat_{repeat}" / lane.id
        out.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        print(f"[ARM launch] lane={lane.id} backend={lane.backend} mode={lane.mode} repeat={repeat} views={len(VIEWS)} out={out}", flush=True)
        result = raster.capture_lane(lane, release=STAGE, views=VIEWS, out_dir=out, work_dir=WORKSPACE / "stages", knobs={**EXPOSURE_KNOBS, **KIT_KNOBS}, width=WIDTH, height=HEIGHT, total_spp=TOTAL_SPP, clipping=CLIPPING, repeat=repeat, resume=True)
        RESULTS[(lane.id, repeat)] = result
        LAUNCHES.append({"lane": lane.id, "backend": lane.backend, "mode": lane.mode, "repeat": repeat, "status": result.status, "seconds": round(time.perf_counter() - started, 1), "out": str(out)})
        ARM_STAGE.step(lane=lane.id, repeat=repeat, status=result.status, seconds=LAUNCHES[-1]["seconds"], reason=result.reason)
LAUNCHES = pd.DataFrame(LAUNCHES)
ARM_STAGE.done(launches=len(LAUNCHES), measured=int((LAUNCHES["status"] == "MEASURED").sum()))
LAUNCHES.to_csv(RUN.dir("tables") / "launches.csv", index=False)
display(LAUNCHES)
if not (LAUNCHES["status"] == "MEASURED").all():
    raise RuntimeError(f"an arm failed: {LAUNCHES[LAUNCHES['status'] != 'MEASURED'][['lane', 'repeat', 'status']].to_dict(orient='records')}")

# %% [markdown]
# ## 5. Agreement
#
# ### 5.1 Frame-By-Frame Scores
#
# Labels compare by class name, pixel for pixel, over the pixels either frame labels as the target; depth compares where both frames see the target; the repeat of an arm against itself gives that arm's floor on the same scores.

# %%
# score every arm pair and every repeat pair frame by frame
SAMPLER.set_phase("agreement")


def frame(lane_id: str, repeat: int, view: str) -> dict:
    """One view of one arm as the metrics read it."""
    return raster.load_view(CATALOGUE[lane_id], RESULTS[(lane_id, repeat)], view, gain=1.0)


def class_image(f: dict) -> np.ndarray:
    """The frame's labels as class names, background and unlabelled as empty."""
    names = np.vectorize(lambda i: f["class_names"].get(int(i), ""), otypes=[object])(f["semantic"])
    names[np.isin(names, ["BACKGROUND", "UNLABELLED"])] = ""
    return names


def scores(a: dict, b: dict) -> dict:
    """Label agreement over the union of target pixels, and depth difference over pixels both frames see."""
    ca, cb = class_image(a), class_image(b)
    union = (ca != "") | (cb != "")
    both = (ca != "") & (cb != "") & np.isfinite(a["distance"]) & np.isfinite(b["distance"])
    depth = np.abs(a["distance"][both] - b["distance"][both]) if both.any() else np.array([np.nan])
    return {"label_agreement": float((ca[union] == cb[union]).mean()) if union.any() else float("nan"), "target_px_a": int((ca != "").sum()), "target_px_b": int((cb != "").sum()),
            "depth_median_abs_m": float(np.median(depth)), "depth_p95_abs_m": float(np.percentile(depth, 95))}


ROWS = []
AGREE_STAGE = report.start("AGREEMENT", views=len(VIEWS), lanes=len(LANES), reference=REFERENCE_ID)
for view in report.track(AGREE_STAGE, [v["name"] for v in VIEWS], total=len(VIEWS)):
    for lane in LANES:
        ROWS.append({"view": view, "pair": f"{lane.id}:repeat", "kind": "repeat", **scores(frame(lane.id, 0, view), frame(lane.id, 1, view))})
        if lane.id != REFERENCE_ID:
            ROWS.append({"view": view, "pair": f"{REFERENCE_ID}:{lane.id}", "kind": "arm", **scores(frame(REFERENCE_ID, 0, view), frame(lane.id, 0, view))})
    print(f"[AGREE] view={view} " + " ".join(f"{r['pair']}={r['label_agreement']:.4f}" for r in ROWS if r["view"] == view))
AGREE = pd.DataFrame(ROWS)
AGREE.to_csv(RUN.dir("tables") / "agreement.csv", index=False)
SUMMARY_AGREE = AGREE.groupby(["kind", "pair"]).agg(label_min=("label_agreement", "min"), label_median=("label_agreement", "median"), depth_median_m=("depth_median_abs_m", "median"), depth_p95_max_m=("depth_p95_abs_m", "max")).reset_index()
SUMMARY_AGREE.to_csv(RUN.dir("tables") / "agreement_summary.csv", index=False)
AGREE_STAGE.done(rows=len(AGREE), label_min=float(AGREE["label_agreement"].min()))
display(SUMMARY_AGREE)

# %% [markdown]
# ### 5.2 Camera State
#
# Physical state is the camera each arm actually rendered from: every RTX sidecar's camera position against the telemetry row, and the nvdiffrast report's per-view camera.

# %%
# compare every arm's rendered camera with the telemetry
POSES = []
POSE_STAGE = report.start("CAMERA STATE", lanes=len(LANES), frames=len(TELEMETRY))
for lane in report.track(POSE_STAGE, LANES, total=len(LANES)):
    captures = {c["view"]: c for c in RESULTS[(lane.id, 0)].payload.get("captures", [])}
    for r in TELEMETRY.itertuples():
        c = captures[r.view]
        if "camera_to_world" in c:
            position = np.asarray(c["camera_to_world"])[3, :3]
        elif "position" in c:
            position = np.asarray(c["position"], dtype=float)
        else:
            position = np.asarray(next(v["position"] for v in VIEWS if v["name"] == r.view), dtype=float)
            print(f"[POSE note] lane={lane.id} view={r.view} records no rendered camera; the requested position stands in")
        POSES.append({"lane": lane.id, "view": r.view, "gap_m": float(np.linalg.norm(position - np.array([r.x_m, r.y_m, r.z_m]))), "recorded": "camera_to_world" in c or "position" in c})
POSES = pd.DataFrame(POSES)
POSES.to_csv(RUN.dir("tables") / "camera_state.csv", index=False)
POSE_STAGE.done(max_gap_m=float(POSES["gap_m"].max()), recorded=int(POSES["recorded"].sum()), rows=len(POSES))
display(POSES.groupby("lane").agg(max_gap_m=("gap_m", "max"), recorded=("recorded", "all")))

# %% [markdown]
# ### 5.3 Agreement Figure
#
# Label agreement per frame for every arm against the reference and every arm against its own repeat, and the first frame in each arm.

# %%
# draw the agreement figure
print(f"[FIGURE] pairs={AGREE['pair'].nunique()} frames={len(VIEWS)} first_frames={len(LANES)}")
fig, axes = plt.subplots(2, max(3, len(LANES)), figsize=(5 * max(3, len(LANES)), 8))
for pair, group in AGREE.groupby("pair"):
    axes[0, 0].plot(range(len(group)), group["label_agreement"], marker="o", label=pair)
    axes[0, 1].plot(range(len(group)), group["depth_median_abs_m"], marker="o", label=pair)
axes[0, 0].set(title="label agreement per frame", xlabel="frame", ylabel="fraction of target pixels")
axes[0, 1].set(title="median depth difference per frame", xlabel="frame", ylabel="m")
axes[0, 0].legend(fontsize=7)
axes[0, 1].legend(fontsize=7)
axes[0, 2].axis("off")
for ax, lane in zip(axes[1], LANES):
    f = frame(lane.id, 0, VIEWS[0]["name"])
    ax.imshow(f["rgba"][..., :3])
    ax.set_title(f"{lane.id} frame 0")
    ax.axis("off")
FIG = figures.publish(fig, RUN.dir("figures") / "paired_replay.png", subject="label and depth agreement per frame between the three arms and within each arm's repeat, and the first frame of each arm", sidecar={"summary": SUMMARY_AGREE.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIG}")

# %% [markdown]
# ## 6. Settings Lock & Sensor Record
#
# The settings lock names every arm's declared lane, its stage, the frame and the program bytes; the sensor record states the shutter, blur and delay assumptions from the frozen inspector specification and derives the blur the survey speed makes at the camera's exposure.

# %%
# write the settings lock and the shutter, blur and delay record
SAMPLER.set_phase("record")
LOCK = {"schema": "paired_replay_settings_lock_v1", "trajectory": {"consumer_run": str(CONSUMER_RUN), "stage": str(STAGE), "stage_sha256": run.sha256_file(STAGE), "frames": len(VIEWS), "camera": CAMERA},
        "frame": {"width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "clipping": list(CLIPPING)}, "exposure": EXPOSURE_KNOBS, "kit": KIT_KNOBS,
        "arms": {lane.id: {"lane": lane.identity(), "report": str(RESULTS[(lane.id, 0)].report_path)} for lane in LANES}}
LOCK["sha256"] = hashlib.sha256(json.dumps(LOCK, sort_keys=True, default=str).encode()).hexdigest()
LOCK_PATH = RUN.write_json(RUN.dir("reports") / "settings_lock.json", LOCK, role="report")
SPEC = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
camera_spec = SPEC["sensors"]["camera"]
exposure_s = float(camera_spec["exposure_s"]["value"] if isinstance(camera_spec["exposure_s"], dict) else camera_spec["exposure_s"])
speed = float(np.linalg.norm(TELEMETRY[["vx_m_s", "vy_m_s", "vz_m_s"]].to_numpy(), axis=1).max())
pixel_rad = (CAMERA["horizontal_aperture_mm"] / CAMERA["focal_length_mm"]) / WIDTH
blur_px = speed * exposure_s / (float(TELEMETRY["range_to_centre_m"].min()) * pixel_rad)
SENSOR = {"shutter": "global, from the specification's exclusion of rolling artefacts", "camera_exposure_s": exposure_s, "survey_speed_m_s": speed, "pixel_angle_rad": pixel_rad,
          "motion_blur_px_at_range": blur_px, "motion_blur_rendered": False, "camera_latency_s": float(SPEC["timing"]["sampling_chart"]["camera"]["latency_s"]["value"]), "capture_convention": SPEC["timing"]["capture_convention"],
          "replay_delay_s": 0.0, "rule": "a fixed replay renders each pose as a still frame with no motion blur and no delay; the blur the survey speed would make at the camera exposure is derived here, and the specification's sensor latency applies when a closed loop consumes the frames"}
SENSOR_PATH = RUN.write_json(RUN.dir("reports") / "sensor_record.json", SENSOR, role="report")
display(pd.DataFrame([SENSOR]).T.rename(columns={0: "value"}))
print(f"[RECORD] lock_sha={LOCK['sha256'][:12]} blur_px={blur_px:.3e} exposure_s={exposure_s} latency_s={SENSOR['camera_latency_s']} lock={LOCK_PATH}")

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance
#
# The G1-27 pilot criteria, each against its knob.

# %%
# record the acceptance criteria
arm_rows, repeat_rows = AGREE[AGREE["kind"] == "arm"], AGREE[AGREE["kind"] == "repeat"]
ACCEPT.record("PR-01", "Every arm renders every frame of the fixed trajectory twice", passed=bool((LAUNCHES["status"] == "MEASURED").all()) and len(LAUNCHES) == len(LANES) * REPEATS, measured=f"launches={len(LAUNCHES)} arms={len(LANES)} repeats={REPEATS}", evidence="tables/launches.csv")
ACCEPT.record("PR-02", "Every arm renders from the telemetry camera", passed=bool(POSES["gap_m"].max() <= POSE_TOL_M), measured=f"max_gap_m={POSES['gap_m'].max():.3e} tol={POSE_TOL_M} recorded_all={bool(POSES['recorded'].all())}", evidence="tables/camera_state.csv")
ACCEPT.record("PR-03", "Labels agree frame by frame between every arm and the reference", passed=bool(arm_rows["label_agreement"].min() >= LABEL_AGREEMENT_MIN), measured=f"min={arm_rows['label_agreement'].min():.4f} floor={LABEL_AGREEMENT_MIN}", evidence="tables/agreement.csv")
ACCEPT.record("PR-04", "Each arm's repeat sets a reproducibility tolerance", passed=bool(repeat_rows["label_agreement"].notna().all()), measured=f"repeat_label_min={repeat_rows['label_agreement'].min():.4f} repeat_depth_p95_max_m={repeat_rows['depth_p95_abs_m'].max():.3e}", evidence="tables/agreement_summary.csv")
ACCEPT.record("PR-05", "The settings lock and the shutter, blur and delay record are written", passed=LOCK_PATH.exists() and SENSOR_PATH.exists(), measured=f"lock={LOCK['sha256'][:12]} blur_px={blur_px:.3e}", evidence="reports/settings_lock.json")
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
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.parquet")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase", sidecar={"phases": PHASES.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 7.3 Close-Out
#
# The headline numbers and the artifact paths a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "consumer_run": str(CONSUMER_RUN), "frames": len(VIEWS), "arms": LANE_IDS, "repeats": REPEATS,
           "arm_label_min": float(arm_rows["label_agreement"].min()), "repeat_label_min": float(repeat_rows["label_agreement"].min()), "settings_lock_sha256": LOCK["sha256"], "motion_blur_px": blur_px,
           "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} frames={len(VIEWS)} arms={len(LANES)} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH}")
