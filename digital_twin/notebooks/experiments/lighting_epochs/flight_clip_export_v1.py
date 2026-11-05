# %% [markdown]
# # Flight Clip Export V1
#
# Lighting epochs study, experiment `flight_clip_export_v1`, protocol `research/studies/lighting_epochs/protocols/flight_clip_export_v1.md`.
#
# The dataset tier of the physics guide's section 13: the published replay stage carries mounted state-fixed cameras, and this experiment exports a time-sampled clip through one persistent Replicator render product, maps every frame to its TDB epoch, assembles the video through the pinned ffmpeg, and verifies the clip actually moves. The world-model variant tier rides behind it: the clip metadata is the conditioning contract, and the cached model artifact's readiness is recorded rather than assumed.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Clip Export](#3-clip-export)
# - [4. Assembly & Motion](#4-assembly--motion)
# - [5. World-Model Readiness](#5-world-model-readiness)
# - [6. Acceptance & Close-Out](#6-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

import dtlib
from dtlib import acceptance, allocation, config, container, figures, kitcontract, mlflow_run, perf, renderstage, report, run, spectral, telemetry

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "flight_clip_export_v1"
STUDY = "lighting_epochs"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation, Attempt Binding & Seed

# %%
# read the granted allocation, bind the attempt, and seed
GRANTED = allocation.detect()
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"][:16], "seed": run.PROJECT_SEED, "commit": GIT["commit"][:12]}]).T.rename(columns={0: "value"}))
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], job=GRANTED.job_id or "absent", budget_mib=GRANTED.budget_mib, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()))

# %% [markdown]
# ## 2. Parameters

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
CLIP_FLIGHT_STAGE = K("CLIP_FLIGHT_STAGE", "/data/shared/assets/digital_twin/flight_stages/versions/v6/flight_stage_jwst.usda", config.as_path)
CLIP_CAMERA = K("CLIP_CAMERA", "/World/Spacecraft/JWST/State/Cameras/ChaseCam")
CLIP_FRAMES = K("CLIP_FRAMES", 48, int, test=K("CLIP_FRAMES_TEST", 8, int))
CLIP_START_TIMECODE = K("CLIP_START_TIMECODE", 0.0, float)
CLIP_TIMECODE_STRIDE = K("CLIP_TIMECODE_STRIDE", 1.0, float)
CLIP_WIDTH = K("CLIP_WIDTH", 1280, int, units="px")
CLIP_HEIGHT = K("CLIP_HEIGHT", 720, int, units="px")
CLIP_RT_SUBFRAMES = K("CLIP_RT_SUBFRAMES", 32, int, units="subframes")
CLIP_WRITER = K("CLIP_WRITER", "auto")
CLIP_FPS = K("CLIP_FPS", 12, int, units="1/s")
CLIP_REQUIRED_MIB = K("CLIP_REQUIRED_MIB", 11602, int, units="MiB")
CLIP_TIMEOUT_S = K("CLIP_TIMEOUT_S", 7200.0, float, units="s")
CLIP_MIN_MOTION = K("CLIP_MIN_MOTION", 1e-4, float, units="fraction")
COSMOS_MODEL_DIR = K("COSMOS_MODEL_DIR", "/data/shared/hf-cache/hub/models--nvidia--Cosmos3-Nano/snapshots/fea6e03ac3d7884b4105ed8ee79fc480fca70965", config.as_path, note="shared world-model snapshot pinned by its Hugging Face revision")
COSMOS_RETRIEVAL_NOTE = K("COSMOS_RETRIEVAL_NOTE", "/data/shared/raw/provenance/cosmos3_nano_record.json", config.as_path, note="retrieval record of the shared snapshot: source, revision, retrieved-at")

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
CLIP_EXPOSURE_TIME_S = K("CLIP_EXPOSURE_TIME_S", 0.02, float, units="s", note="contract exposure for the session; the writer captures the renderer's output directly")

FIGURE_DPI = K("FIGURE_DPI", 140, int, units="dpi")
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 5.0, float, units="s")
CONFIG_HASH = K.freeze()
FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(target=TARGET), run_mode=K.run_mode))
display(FLOOR_CHECKS if len(FLOOR_CHECKS) else pd.DataFrame([{"floors": 0, "note": "no knob in this stage maps to a ratified floor"}]))
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("CONFIG", stage=EXPERIMENT, run_mode=K.run_mode, knobs=len(K), config_hash=CONFIG_HASH[:16])

# %% [markdown]
# ### 2.1 Run Directory & Telemetry

# %%
# open the run tree, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("clips",), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, clips=RUN.dir("clips"), mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Clip Export
#
# ### 3.1 Render The Clip
#
# One container job step runs `programs.clip_export`: one persistent render product on the mounted chase camera, the timeline stepped across the replay's authored time codes, every frame captured by the registered writer. A missing budget blocks with the measured deficit.

# %%
# run the clip export as an in-allocation container step, budget gated
TEL.set_phase("clip_export")
stage = report.start("CLIP EXPORT", scene=CLIP_FLIGHT_STAGE.name, camera=CLIP_CAMERA, frames=CLIP_FRAMES, subframes=CLIP_RT_SUBFRAMES)
CLIP_BLOCKER = ""
try:
    allocation.require(GRANTED, CLIP_REQUIRED_MIB, what="the clip render session")
except allocation.AllocationError as exc:
    CLIP_BLOCKER = str(exc)
CLIP_REPORT = {}
CLIP_DIR = RUN.dir("clips") / "jwst_chase"
if not CLIP_BLOCKER:
    contract = kitcontract.build(exposure=renderstage.exposure_from_knobs(K.values(), exposure_time_s=CLIP_EXPOSURE_TIME_S), denoiser=bool(RENDER_DENOISER), experience=str(KIT_EXPERIENCE))
    contract_path = CLIP_DIR / "kit_contract.json"
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    report_path = CLIP_DIR / "clip_report.json"
    argv = [
        container.PYTHON, "-m", "programs.clip_export",
        "--scene", str(CLIP_FLIGHT_STAGE),
        "--contract", str(contract_path),
        "--out-dir", str(CLIP_DIR),
        "--report", str(report_path),
        "--camera", CLIP_CAMERA,
        "--frames", str(CLIP_FRAMES),
        "--start-timecode", str(CLIP_START_TIMECODE),
        "--timecode-stride", str(CLIP_TIMECODE_STRIDE),
        "--width", str(CLIP_WIDTH),
        "--height", str(CLIP_HEIGHT),
        "--rt-subframes", str(CLIP_RT_SUBFRAMES),
        "--writer", str(CLIP_WRITER),
    ]
    step_result = container.run_step(argv, log_path=RUN.dir("logs") / "clip_export.log", timeout_s=CLIP_TIMEOUT_S, env={"DT_KIT_WARMUP_STEPS": str(int(KIT_WARMUP_STEPS))}, check=False, cache_name="clip_export")
    if not report_path.exists():
        raise RuntimeError(f"the clip export wrote no report; returncode={step_result.returncode} log={step_result.log_path}")
    CLIP_REPORT = json.loads(report_path.read_text(encoding="utf-8"))
    RUN.register(report_path, role="report")
    if CLIP_REPORT["status"] != "MEASURED":
        raise RuntimeError(f"clip export failed: {CLIP_REPORT.get('failure', 'unknown')}")
    stage.done("MEASURED", writer=CLIP_REPORT["writer"], produced=CLIP_REPORT["frames"]["produced_files"], suite_elapsed_s=CLIP_REPORT["elapsed_s"])
else:
    print(f"clip export BLOCKED: {CLIP_BLOCKER}")
    stage.done("BLOCKED", blocker=CLIP_BLOCKER[:160])

# %% [markdown]
# ## 4. Assembly & Motion
#
# ### 4.1 Assemble The Video & Gate The Motion
#
# The frame sequence assembles through the pinned ffmpeg, and the mean absolute frame-to-frame luminance difference must clear the motion floor: a replayed stage that renders a static clip is a time-sampling defect, the exact failure mode the epoch companion stages exist to prevent.

# %%
# assemble the video and measure the frame-to-frame motion
TEL.set_phase("assembly_and_motion")
stage = report.start("ASSEMBLY", fps=CLIP_FPS)
MOTION_FRACTION, VIDEO_PATH, frame_files = float("nan"), None, []
if CLIP_REPORT:
    frame_files = sorted((CLIP_DIR / "frames").rglob("*.png"))
    lumas = []
    for path in frame_files:
        image = plt.imread(path)
        lumas.append(float((image[..., :3] @ spectral.REC709_LUMA_WEIGHTS).mean()))
    lumas = np.asarray(lumas)
    diffs = np.abs(np.diff(lumas))
    MOTION_FRACTION = float(diffs.mean() / max(lumas.mean(), 1e-12))
    VIDEO_PATH = CLIP_DIR / "jwst_chase.mp4"
    pattern_dir = frame_files[0].parent
    ffmpeg = subprocess.run(["ffmpeg", "-y", "-framerate", str(CLIP_FPS), "-pattern_type", "glob", "-i", str(pattern_dir / "*.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(VIDEO_PATH)], capture_output=True, text=True)
    if ffmpeg.returncode != 0:
        raise RuntimeError(f"ffmpeg assembly failed: {ffmpeg.stderr[-400:]}")
    RUN.register(VIDEO_PATH, role="dataset")
    print(f"assembled {VIDEO_PATH.name}: {len(frame_files)} frames, mean luma {lumas.mean():.4f}, motion fraction {MOTION_FRACTION:.5f}")
    stage.done("MEASURED", frames=len(frame_files), motion_fraction=round(MOTION_FRACTION, 6), video=VIDEO_PATH.name)
else:
    stage.done("SKIPPED", reason=CLIP_BLOCKER or "no clip")
MOTION_OK = bool(CLIP_REPORT) and MOTION_FRACTION >= CLIP_MIN_MOTION

# %% [markdown]
# ### 4.2 Contact Sheet

# %%
# draw a contact sheet of evenly spaced frames
stage = report.start("CONTACT SHEET", frames=len(frame_files))
if frame_files:
    picks = frame_files[:: max(len(frame_files) // 6, 1)][:6]
    fig, axes = plt.subplots(1, len(picks), figsize=(3.2 * len(picks), 2.4))
    for ax, path in zip(np.atleast_1d(axes), picks, strict=False):
        ax.imshow(plt.imread(path))
        ax.set_title(path.stem[-12:], fontsize=7)
        ax.axis("off")
    fig.suptitle(f"Chase-camera clip, {len(frame_files)} frames, motion fraction {MOTION_FRACTION:.5f}")
    figures.publish(
        fig,
        RUN.dir("figures") / "clip_contact_sheet.png",
        subject="evenly spaced frames of the exported chase-camera clip across the replayed epochs",
        sidecar={"run_id": RUN.run_id, "frames": len(frame_files), "motion_fraction": MOTION_FRACTION, "writer": CLIP_REPORT.get("writer"), "camera": CLIP_CAMERA},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", picks=len(picks))
else:
    stage.done("SKIPPED", reason="no frames")

# %% [markdown]
# ## 5. World-Model Readiness
#
# ### 5.1 Cached Model Artifact
#
# Variant generation is a follow-up stage; this run records whether the world-model snapshot is cached with its retrieval note, and what the exported clip contract provides it. Environment pins for the generation stage resolve from the model card at that stage, never from memory.

# %%
# record the cached model artifact state and the conditioning contract
TEL.set_phase("world_model_readiness")
stage = report.start("WORLD MODEL", model_dir=COSMOS_MODEL_DIR)
weight_files = sorted(COSMOS_MODEL_DIR.rglob("*.safetensors")) if COSMOS_MODEL_DIR.is_dir() else []
weight_bytes = sum(path.stat().st_size for path in weight_files)
retrieval_note = COSMOS_RETRIEVAL_NOTE
COSMOS_READY = bool(weight_files) and retrieval_note.exists()
READINESS = {
    "model_dir": str(COSMOS_MODEL_DIR),
    "weight_files": len(weight_files),
    "weight_bytes": int(weight_bytes),
    "retrieval_note": retrieval_note.read_text(encoding="utf-8").strip() if retrieval_note.exists() else "absent",
    "conditioning_contract": str(CLIP_DIR / "clip_metadata.json") if CLIP_REPORT else "absent",
    "generation_stage": "defined_not_executed; pins resolve from the model card at that stage",
}
RUN.write_json(RUN.dir("reports") / "world_model_readiness.json", READINESS, role="report")
display(pd.DataFrame([READINESS]).T.rename(columns={0: "value"}))
stage.done("MEASURED" if COSMOS_READY else "BLOCKED", weight_files=len(weight_files), weight_gib=round(weight_bytes / 2**30, 2))

# %% [markdown]
# ## 6. Acceptance & Close-Out
#
# ### 6.1 Acceptance Criteria

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=4)
ACCEPT.record(
    "CE-01",
    "The writer produces the requested frame count through one persistent render product",
    passed=(CLIP_REPORT["frames"]["produced_files"] >= CLIP_FRAMES if CLIP_REPORT else None),
    measured=(f"produced={CLIP_REPORT['frames']['produced_files']} requested={CLIP_FRAMES} writer={CLIP_REPORT['writer']}" if CLIP_REPORT else f"unmeasured: {CLIP_BLOCKER}"),
    evidence=str(CLIP_DIR),
)
ACCEPT.record(
    "CE-02",
    "The clip moves: the frame-to-frame luminance difference clears the motion floor",
    passed=(MOTION_OK if CLIP_REPORT else None),
    measured=(f"motion_fraction={MOTION_FRACTION:.6f} floor={CLIP_MIN_MOTION}" if CLIP_REPORT else f"unmeasured: {CLIP_BLOCKER}"),
    evidence=str(RUN.dir("figures") / "clip_contact_sheet.png"),
)
ACCEPT.record(
    "CE-03",
    "The metadata carries the stage identity, camera mounting, and the full frame-to-epoch map",
    passed=((CLIP_DIR / "clip_metadata.json").exists() and len(CLIP_REPORT.get("frame_map", [])) == CLIP_FRAMES if CLIP_REPORT else None),
    measured=(f"metadata={CLIP_DIR / 'clip_metadata.json'} frame_map_rows={len(CLIP_REPORT.get('frame_map', []))}" if CLIP_REPORT else f"unmeasured: {CLIP_BLOCKER}"),
    evidence=str(CLIP_DIR / "clip_metadata.json"),
)
ACCEPT.record(
    "CE-04",
    "The world-model snapshot is cached with its retrieval note for the follow-up generation stage",
    passed=COSMOS_READY if COSMOS_READY else None,
    measured=f"weight_files={len(weight_files)} weight_gib={weight_bytes / 2**30:.2f} note={'present' if retrieval_note.exists() else 'absent'}",
    evidence=str(RUN.dir("reports") / "world_model_readiness.json"),
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 6.2 Run Manifest, Compute & Summary

# %%
# write the manifest, stop sampling, and close the run
stage = report.start("CLOSE", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
display(MANIFEST_ROWS)
RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if not COMPUTE.empty:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, GPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "peak_gpu_mib": TEL.peak_gpu_mib(), "phases": sorted(COMPUTE["phase"].astype(str).unique().tolist())}, dpi=FIGURE_DPI)
    PHASE_TABLE = perf.phase_table(COMPUTE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    display(PHASE_TABLE)
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "run_mode": K.run_mode,
    "attempt": ATTEMPT["attempt_id"],
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "writer": CLIP_REPORT.get("writer", "none"),
    "frames": CLIP_REPORT.get("frames", {}),
    "motion_fraction": MOTION_FRACTION,
    "cosmos_ready": COSMOS_READY,
    "blocker": CLIP_BLOCKER or "none",
    "artifacts": len(RUN.artifacts),
    "mlflow": TRACKER.state(),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "protocol_sha256": ATTEMPT["protocol_sha256"], "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_fail": float(ACCEPT.counts["FAIL"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([{k: str(v)[:70] for k, v in SUMMARY.items()}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)

# %% [markdown]
# ### 6.3 Feeds Into
#
# The clip and its metadata are the conditioning contract for the world-model variant stage; label validation for generated variants gates against the metadata's stage identity and camera mounting so a variant that breaks correspondence is refused, per the physics guide's section 13.
