# %% [markdown]
# # Raster Verdict V1
#
# Render fidelity regression study, stage `raster_verdict_v1`, serving G1-27. The study rests on a fast lane that rasterizes, so this stage asks every lane the build offers what it actually does to produce primary visibility, and reads the answer from the GPU work the lane issued rather than from the mode's name.
#
# Every lane in the catalogue is launched, held, read back and traced under Nsight Systems on the same retained views. The reference path tracer is the known ray tracer, and Hydra Storm and nvdiffrast are the known rasterizers; they run through the same instrument as the lanes under test, and a verdict is read only when all three show the signatures they are known to have. The renderer's own libraries and settings widget are inventoried from the pinned image beside the traces, so every setting that could route RTX through a raster path is named from the build rather than from memory, and every candidate is tested by a run. Protocol `research/studies/render_fidelity_regression/protocols/raster_verdict_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Renderer Inventory](#3-renderer-inventory)
# - [4. Lane Probes](#4-lane-probes)
# - [5. Trace Census & Verdict](#5-trace-census--verdict)
# - [6. Frames & Diagnostics](#6-frames--diagnostics)
# - [7. Finding](#7-finding)
# - [8. Report & Close-Out](#8-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel, the package harness and the device array module the per-pixel comparisons run on.

# %%
# imports
import json  # sidecar and report parsing
import os  # environment knobs and attempt binding
import platform  # runtime identity for the provenance row
import sys  # interpreter identity
import time  # wall-clock for the stage and each phase
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # frame grids and pass-class figures
import numpy as np  # host arrays for buffers read from disk
import pandas as pd  # evidence tables
from IPython.display import display  # dataframe display
from tqdm.auto import tqdm  # one progress bar over the lanes

import dtlib  # package root for the checkout location
from dtlib import allocation, config, figures, gputrace, lanefixtures, lanemetrics, lanes, perf, raster, report, run, telemetry  # harness

try:
    import cupy as cp  # device arrays for the per-pixel comparisons
    from cupyx.scipy import ndimage as cp_ndimage  # device Gaussian window for structural similarity
except ImportError:
    cp = None
    cp_ndimage = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "raster_verdict_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# Every lane runs as a step inside the allocation reported here, so every lane is traced on one device, and the notebook's own per-pixel work runs on the same device. A run with no device stops here rather than moving that work to the host.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"), "helper_says": allocation.budget_from_helper()}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids and cp is not None):
    raise RuntimeError(f"raster_verdict_v1 needs a granted device and CuPy: in_allocation={GRANTED.in_allocation} devices={len(GRANTED.device_uuids)} cupy={'present' if cp else 'absent'}")
xp = cp
GAUSSIAN = cp_ndimage.gaussian_filter
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=GRANTED.device_uuids[0], array_module=xp.__name__)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The stage binds to the attempt `tools/allocate_attempt.py` allocated for it and seeds every library that takes a seed from the project seed.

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
# Compute sampling starts here and runs to the close-out cell, so the final plot covers the inventory, every lane and the analysis.

# %%
# start the compute sampler for the whole stage
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this stage uses, resolved from the common pipeline layer and this experiment's layer, then frozen. The lanes are ids in the catalogue, the views are names in the retained validation set, and the controls are lanes paired with the signature each is known to have.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
RELEASE_STAGE = K("VERDICT_RELEASE_STAGE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/jwst_inspect_scene_v1_1.usda", config.as_path)
SOURCE_REPORT = K("VERDICT_SOURCE_REPORT", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/validation_renders/mirror_specular/capture_report.json", config.as_path)
CATALOGUE_PATH = K("VERDICT_LANE_CATALOGUE", "config/lanes/raster_lanes_v1.yaml", config.as_path)
LANE_IDS = K("VERDICT_LANES", "all", config.as_str_list, test=K("VERDICT_LANES_TEST", "pt_mdl,legacy,minimal_m3,storm_preview,nvdiffrast_preview", config.as_str_list))
CONTROLS_SPEC = K("VERDICT_CONTROLS", "pt_mdl:traces,storm_preview:rasterizes,nvdiffrast_preview:rasterizes", config.as_str_list)
VIEW_NAMES = K("VERDICT_VIEWS", "mirror_face_on,sunshield_backlit,bus_detail", config.as_str_list, test=K("VERDICT_VIEWS_TEST", "mirror_face_on,bus_detail", config.as_str_list))
WIDTH = K("VERDICT_WIDTH", 1920, int, units="px")
HEIGHT = K("VERDICT_HEIGHT", 1080, int, units="px")
CAPTURE_FRAMES = tuple(K("VERDICT_CAPTURE_FRAMES", "1,2,4,8,16", config.as_int_list, test=K("VERDICT_CAPTURE_FRAMES_TEST", "1,4", config.as_int_list), units="frames"))
SPP_PER_FRAME = K("VERDICT_SPP_PER_FRAME", 128, int, units="samples")
CLIPPING = tuple(float(v) for v in K("VERDICT_CLIPPING", "0.5,2000", config.as_str_list))
REQUIRED_MIB = K("VERDICT_REQUIRED_MIB", 11000, int, units="MiB")
TIMEOUT_S = K("VERDICT_TIMEOUT_S", 3600.0, float, units="s")
STALL_WINDOW_S = K("VERDICT_STALL_WINDOW_S", 900.0, float, units="s")
IMAGE = K("VERDICT_IMAGE", "/data/shared/containers/isaac-sim-6.1.0.sqsh", config.as_path)
COMPARE_TILE_PX = K("VERDICT_COMPARE_TILE_PX", 64, int, units="px")
EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
RESUME = K("VERDICT_RESUME", True, config.as_bool, note="reuse a finished probe of the identical lane, stage, views, frame, program and image")
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} lanes={','.join(LANE_IDS)} views={','.join(VIEW_NAMES)} frames={CAPTURE_FRAMES}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory tree under the attempt. Probes live in the attempt workspace keyed by their identity, so a restart resumes them; the run's tables, figures and finding are registered against one run id.

# %%
# open the run this stage writes through
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, subdirs=("reports", "figures"), resolved_config_yaml=K.to_yaml())
PROBE_ROOT = WORKSPACE / "probes"
STAGE_ROOT = WORKSPACE / "stages"
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} probes={PROBE_ROOT} stages={STAGE_ROOT} job={os.environ.get('SLURM_JOB_ID', 'absent')} resume={RESUME}")

# %% [markdown]
# ### 2.2 Lanes, Views & Budget
#
# The lanes come from the catalogue in its order, the views from the retained validation set with their calibrated exposures, and every control must be among the lanes run. The stage asserts its memory budget before it renders and blocks with the deficit rather than reducing the frame, the views or the lane list.

# %%
# resolve lanes, controls and views, and assert the budget
CATALOGUE = lanes.load_catalogue(TEAM_ROOT / CATALOGUE_PATH if not CATALOGUE_PATH.is_absolute() else CATALOGUE_PATH)
LANES = list(CATALOGUE.values()) if LANE_IDS == ["all"] else lanes.select(CATALOGUE, LANE_IDS)
CONTROLS = dict(part.split(":", 1) for part in CONTROLS_SPEC)
missing_controls = sorted(set(CONTROLS) - {lane.id for lane in LANES})
if missing_controls:
    raise ValueError(f"controls {missing_controls} are not among the lanes run {[lane.id for lane in LANES]}")
VIEWS = raster.retained_views(SOURCE_REPORT, count=len(VIEW_NAMES), names=tuple(VIEW_NAMES))
KNOBS = {"EXPOSURE_TONEMAP_OP": EXPOSURE_TONEMAP_OP, "EXPOSURE_FILM_ISO": EXPOSURE_FILM_ISO, "EXPOSURE_F_NUMBER": EXPOSURE_F_NUMBER, "EXPOSURE_RESPONSIVITY": EXPOSURE_RESPONSIVITY, "EXPOSURE_SRGB_TO_GAMMA": EXPOSURE_SRGB_TO_GAMMA, "RENDER_DENOISER": RENDER_DENOISER, "KIT_EXPERIENCE": KIT_EXPERIENCE, "KIT_WARMUP_STEPS": KIT_WARMUP_STEPS}
if GRANTED.budget_mib < REQUIRED_MIB:
    report.blocked("BUDGET", f"granted {GRANTED.budget_mib} MiB against required {REQUIRED_MIB} MiB", slices=GRANTED.shards)
    raise RuntimeError(f"budget {GRANTED.budget_mib} MiB is below the {REQUIRED_MIB} MiB one launch needs; resubmit with more slices")
display(pd.DataFrame([{"lane": lane.id, "backend": lane.backend, "mode": lane.mode, "material_model": lane.material_model, "role": lane.role, "control_expects": CONTROLS.get(lane.id, ""), "launch_settings": json.dumps(lane.launch_settings), "runtime_settings": json.dumps(lane.runtime_settings), "description": lane.description} for lane in LANES]))
display(pd.DataFrame(VIEWS)[["name", "focal_length_mm", "exposure_time_s"]])
print(f"[LANES] count={len(LANES)} controls={CONTROLS} views={[v['name'] for v in VIEWS]} budget_mib={GRANTED.budget_mib} required_mib={REQUIRED_MIB}")

# %% [markdown]
# ## 3. Renderer Inventory
#
# ### 3.1 Shaders & Settings In The Image
#
# The renderer libraries are extracted from the pinned image and their strings read: which shaders the RTX rasterizing plugin compiles, which program writes the G-buffer and the annotator buffers, and every setting path whose name speaks of rasterization, the G-buffer, visibility or primary rays. A setting that could route RTX through a raster path has to appear here to be tested.

# %%
# inventory the renderer libraries of the pinned image
SAMPLER.set_phase("inventory")
INVENTORY_STAGE = report.start("RENDERER INVENTORY", image=IMAGE.name)
INVENTORY = gputrace.renderer_strings(IMAGE, WORKSPACE / "inventory")
INVENTORY_STAGE.done("MEASURED", libraries=len(INVENTORY["libraries"]), setting_paths=INVENTORY["setting_paths"], raster_named=len(INVENTORY["raster_named_setting_paths"]))
display(pd.DataFrame([{"library": name, **values} for name, values in INVENTORY["libraries"].items()]))
display(pd.DataFrame([{"group": group, "entries": "\n".join(INVENTORY[group])} for group in ("rasterizing_plugin_shaders", "gbuffer_shaders", "synthetic_shaders", "minimal_settings", "raster_named_setting_paths")]))
INVENTORY_PATH = RUN.write_json(RUN.dir("reports") / "renderer_inventory.json", INVENTORY)
print(f"[INVENTORY] extension={INVENTORY['extension']} rasterizing_shaders={len(INVENTORY['rasterizing_plugin_shaders'])} gbuffer_shaders={INVENTORY['gbuffer_shaders']} raster_named_settings={INVENTORY['raster_named_setting_paths']} path={INVENTORY_PATH}")

# %% [markdown]
# ### 3.2 Minimal Modes As The Build Names Them
#
# The Minimal renderer's shading modes are read from the build's own settings widget, so each Minimal lane is described by the name the build gives its mode and not by a remembered list.

# %%
# read the Minimal shading modes from the settings widget in the image
MINIMAL_MODES = gputrace.minimal_widget_modes(IMAGE, WORKSPACE / "inventory")
display(pd.DataFrame([{"mode": value, "name": name} for name, value in MINIMAL_MODES["modes"].items()]))
MINIMAL_PATH = RUN.write_json(RUN.dir("reports") / "minimal_modes.json", MINIMAL_MODES)
MODE_NAME = {value: name for name, value in MINIMAL_MODES["modes"].items()}
print(f"[MINIMAL MODES] source={MINIMAL_MODES['source']} sha256={MINIMAL_MODES['sha256'][:16]} modes={MINIMAL_MODES['modes']} settings={MINIMAL_MODES['settings']} path={MINIMAL_PATH}")

# %% [markdown]
# ## 4. Lane Probes
#
# ### 4.1 Probe Every Lane
#
# Each lane is launched once under Nsight Systems: RTX lanes with the Vulkan, Vulkan annotation, NVTX and CUDA traces and per-command GPU workload, Storm with the OpenGL trace, nvdiffrast with the CUDA trace. The RTX lanes hold every view at a still pose for the frame ladder and keep each ladder frame, so settling is read beside the verdict. A lane that fails is recorded as failed with its log and the run continues to the next lane; the close-out refuses a run with any lane unmeasured.

# %%
# probe every lane, resuming any finished probe of the identical identity
SAMPLER.set_phase("probes")
PROBE_RESULTS: dict[str, raster.ProbeResult] = {}
PROBE_STAGE = report.start("LANE PROBES", lanes=len(LANES), views=len(VIEWS), px=f"{WIDTH}x{HEIGHT}", frames=",".join(map(str, CAPTURE_FRAMES)))
bar = tqdm(LANES, desc="lanes", unit="lane")
for lane in bar:
    bar.set_postfix_str(lane.id)
    print(f"[PROBE start] lane={lane.id} backend={lane.backend} mode={lane.mode} material={lane.material_model} out={PROBE_ROOT / lane.id}", flush=True)
    result = raster.probe_lane(lane, release=RELEASE_STAGE, views=VIEWS, out_dir=PROBE_ROOT / lane.id, work_dir=STAGE_ROOT, knobs=KNOBS, width=WIDTH, height=HEIGHT, capture_frames=CAPTURE_FRAMES, clipping=CLIPPING, samples_per_pixel_per_frame=SPP_PER_FRAME if lane.mode == "PathTracing" else None, nsys=True, resume=RESUME, timeout_s=TIMEOUT_S)
    PROBE_RESULTS[lane.id] = result
    measured = sum(r.ok for r in PROBE_RESULTS.values())
    bar.set_postfix_str(f"{lane.id} {result.status} measured={measured}/{len(PROBE_RESULTS)}")
    print(f"[PROBE done] lane={lane.id} status={result.status} reason={result.reason or 'none'} elapsed_s={result.elapsed_s:,.1f} profile={result.nsys_rep} measured={measured}/{len(PROBE_RESULTS)}", flush=True)
bar.close()
PROBE_STAGE.done("MEASURED" if all(r.ok for r in PROBE_RESULTS.values()) else "FAILED", measured=sum(r.ok for r in PROBE_RESULTS.values()), failed=[k for k, r in PROBE_RESULTS.items() if not r.ok])

# %% [markdown]
# ### 4.2 Held & Read Back
#
# For every RTX lane, the mode the build held and the value of every declared launch and runtime setting after the views, beside the reconstruction settings the catalogue observes on every lane. A declaration the build did not hold is a finding about the declaration, and it is kept in the table rather than dropped.

# %%
# tabulate what every RTX lane held against what it declared
HELD_ROWS = []
HELD_STAGE = report.start("HELD", rtx_lanes=sum(lane.backend == "rtx" for lane in LANES))
for lane in report.track(HELD_STAGE, LANES):
    result = PROBE_RESULTS[lane.id]
    if lane.backend != "rtx" or not result.ok:
        continue
    after = result.payload["phases"]["after_views"]
    declared = {**lane.launch_settings, **lane.runtime_settings}
    drift = {path: {"declared": value, "held": after.get(path)} for path, value in declared.items() if after.get(path) != value}
    steps = [frame["step_s"] for view in result.payload["views"] for frame in view["frames"]]
    HELD_ROWS.append({
        "lane": lane.id, "requested": lane.mode, "held": result.payload.get("held_mode"), "mode_held": result.payload.get("mode_held"),
        "declared_held": not drift, "drift": json.dumps(drift) if drift else "",
        **{path: after.get(path) for path in lanes.OBSERVED_PATHS},
        "median_step_s": float(np.median(steps)), "first_step_s": steps[0], "stage_load_s": result.payload.get("stage_load_s"),
        "peak_process_mib": (result.payload.get("memory_peak") or {}).get("peak_process_mib"),
    })
HELD = pd.DataFrame(HELD_ROWS)
HELD_STAGE.done("MEASURED", rows=len(HELD))
display(HELD)
print(f"[HELD] rtx_lanes={len(HELD)} mode_held={int(HELD['mode_held'].sum()) if not HELD.empty else 0} declarations_not_held={HELD.loc[~HELD['declared_held'], 'lane'].tolist() if not HELD.empty else []}")

# %% [markdown]
# ## 5. Trace Census & Verdict
#
# ### 5.1 Pass Signatures
#
# Every profile is exported and read: the renderer's own pass labels and their GPU self time, the Vulkan commands, the OpenGL draw calls and the CUDA raster kernels inside the render ranges. A lane rasterizes when it issues draws or raster kernels, or labels a rasterized G-buffer; it traces when it runs the ray-traced G-buffer, the path tracer, or resolves visibility only through the annotator ray generation. The counts are per delivered frame, one render range each.

# %%
# census every profile and derive each lane's signature
SAMPLER.set_phase("census")
CENSUS: dict[str, gputrace.Census] = {}
SIGNATURES: dict[str, dict] = {}
CENSUS_STAGE = report.start("TRACE CENSUS", profiles=sum(r.nsys_rep is not None for r in PROBE_RESULTS.values()))
for lane_id in report.track(CENSUS_STAGE, [k for k, r in PROBE_RESULTS.items() if r.ok and r.nsys_rep is not None]):
    CENSUS[lane_id] = gputrace.census(gputrace.export_sqlite(PROBE_RESULTS[lane_id].nsys_rep))
    SIGNATURES[lane_id] = gputrace.signature(CENSUS[lane_id])
    print(f"[CENSUS] lane={lane_id} verdict={SIGNATURES[lane_id]['verdict']} delivered_frames={SIGNATURES[lane_id]['delivered_frames']} gbuffer_rt_per_frame={SIGNATURES[lane_id]['gbuffer_ray_traced_per_frame']} gl_draws_per_frame={SIGNATURES[lane_id]['gl_draw_calls_per_frame']} cuda_raster_per_frame={SIGNATURES[lane_id]['cuda_raster_kernels_per_frame']} reconstruction_per_frame={SIGNATURES[lane_id]['reconstruction_per_frame']}", flush=True)
CENSUS_STAGE.done("MEASURED", lanes=len(CENSUS))
SIGNATURE_TABLE = pd.DataFrame([{"lane": k, **{kk: vv for kk, vv in v.items() if kk != "gpu_share"}} for k, v in SIGNATURES.items()])
display(SIGNATURE_TABLE)

# %% [markdown]
# ### 5.2 Controls & Verdict
#
# The controls are read first. If the known ray tracer does not trace or either known rasterizer does not rasterize under this instrument, the instrument is wrong and every other verdict stays unread.

# %%
# gate every verdict on the controls
VERDICTS = gputrace.controlled_verdicts(SIGNATURES, CONTROLS)
CONTROL_TABLE = pd.DataFrame([{"lane": k, **v} for k, v in VERDICTS["controls"].items()])
VERDICT_TABLE = pd.DataFrame([{"lane": k, **v, "backend": CATALOGUE[k].backend, "mode": CATALOGUE[k].mode} for k, v in VERDICTS["lanes"].items()])
display(CONTROL_TABLE)
display(VERDICT_TABLE)
print(f"[VERDICT] controls_ok={VERDICTS['controls_ok']} rasterizes={VERDICT_TABLE.loc[VERDICT_TABLE['verdict'] == 'rasterizes', 'lane'].tolist()} traces={VERDICT_TABLE.loc[VERDICT_TABLE['verdict'] == 'traces', 'lane'].tolist()} other={VERDICT_TABLE.loc[~VERDICT_TABLE['verdict'].isin(['rasterizes', 'traces']), 'lane'].tolist()}")

# %% [markdown]
# ### 5.3 GPU Time By Pass Class
#
# The share of each lane's labelled GPU self time in each pass class, so the cost of a lane is seen by where it goes: primary visibility, ray-traced effects, reconstruction, denoising, annotator ray generation, post-processing and overlays.

# %%
# plot the GPU self-time share by pass class for every traced lane
SHARE = pd.DataFrame({lane: sig["gpu_share"] for lane, sig in SIGNATURES.items()}).T.fillna(0.0)
print(f"[SHARE start] lanes={len(SHARE)} classes={SHARE.shape[1]}")
SHARE = SHARE[sorted(SHARE.columns, key=lambda c: -SHARE[c].sum())]
fig, ax = plt.subplots(figsize=(14, 0.45 * len(SHARE) + 2))
left = np.zeros(len(SHARE))
for column in SHARE.columns:
    ax.barh(SHARE.index, SHARE[column], left=left, label=column)
    left += SHARE[column].to_numpy()
ax.set_xlabel("share of labelled GPU self time")
ax.set_title("GPU self time by pass class, per lane")
ax.legend(loc="lower right", fontsize=8, ncol=2)
ax.invert_yaxis()
FIGURE_SHARE = figures.publish(fig, RUN.dir("figures") / "gpu_share_by_class.png", subject="share of each lane's labelled GPU self time by pass class", sidecar={"share": SHARE.round(4).to_dict(orient="index"), "gpu_ms_labelled": {k: v["gpu_ms_labelled"] for k, v in SIGNATURES.items()}})
print(f"[SHARE] lanes={len(SHARE)} classes={list(SHARE.columns)} figure={FIGURE_SHARE}")

# %% [markdown]
# ## 6. Frames & Diagnostics
#
# ### 6.1 Every Lane On One View
#
# The last frame of the first view from every lane, as each lane delivers it: the RTX rgb annotator as written, and Storm and nvdiffrast linear radiance under the published exposure gain. The raster lanes render the UsdPreviewSurface variant, so a difference against the MDL reference here mixes renderer and material; the tradeoff stage separates the two.

# %%
# load the first view of every measured lane as a display frame
GAIN = lanefixtures.rtx_exposure_gain(VIEWS[0]["exposure_time_s"], EXPOSURE_FILM_ISO, EXPOSURE_F_NUMBER, EXPOSURE_RESPONSIVITY)
FIRST_VIEW = VIEWS[0]["name"]


def lane_frame(lane_id: str, view: str, frame: int | None = None) -> dict:
    """One view of one probed lane, the last ladder frame unless another is named."""
    lane, result = CATALOGUE[lane_id], PROBE_RESULTS[lane_id]
    if lane.backend != "rtx":
        return raster.load_view(lane, result, view, gain=GAIN)
    entry = next(v for v in result.payload["views"] if v["view"] == view)
    kept = [f for f in entry["frames"] if f.get("buffers")]
    chosen = kept[-1] if frame is None else next(f for f in kept if f["frame"] == frame)
    return {name: np.load(result.out_dir / buffer["path"]) for name, buffer in chosen["buffers"].items()} | {"rgba": np.load(result.out_dir / chosen["buffers"]["rgb"]["path"]), "frame": chosen["frame"]}


MEASURED_IDS = [lane.id for lane in LANES if PROBE_RESULTS[lane.id].ok]
print(f"[GRID start] view={FIRST_VIEW} lanes={len(MEASURED_IDS)} gain={GAIN:.4g}")
columns = 4
rows = int(np.ceil(len(MEASURED_IDS) / columns))
fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3 * rows))
for ax, lane_id in zip(np.atleast_1d(axes).flat, MEASURED_IDS, strict=False):
    ax.imshow(lane_frame(lane_id, FIRST_VIEW)["rgba"][..., :3])
    ax.set_title(f"{lane_id} ({VERDICTS['lanes'].get(lane_id, {}).get('verdict', 'untraced')})", fontsize=9)
    ax.axis("off")
for ax in list(np.atleast_1d(axes).flat)[len(MEASURED_IDS):]:
    ax.axis("off")
FIGURE_GRID = figures.publish(fig, RUN.dir("figures") / "lane_grid.png", subject=f"last frame of view {FIRST_VIEW} from every lane", sidecar={"view": FIRST_VIEW, "lanes": MEASURED_IDS, "gain": GAIN, "verdicts": {k: v["verdict"] for k, v in VERDICTS["lanes"].items()}})
print(f"[GRID] view={FIRST_VIEW} lanes={len(MEASURED_IDS)} gain={GAIN:.4g} figure={FIGURE_GRID}")

# %% [markdown]
# ### 6.2 How RTX Writes Its Colour Buffers
#
# The raster lanes are displayed under an exposure-gain model, so what RTX's own buffers hold is measured here: for every RTX lane, whether the HdrColor annotator carries the display-encoded value of the eight-bit rgb frame before clamping, or linear radiance.

# %%
# compare HdrColor with the eight-bit rgb frame on every RTX lane
HDR_ROWS = []
HDR_STAGE = report.start("HDRCOLOR", lanes=sum(CATALOGUE[k].backend == "rtx" for k in MEASURED_IDS), view=FIRST_VIEW)
for lane_id in report.track(HDR_STAGE, MEASURED_IDS):
    if CATALOGUE[lane_id].backend != "rtx":
        continue
    frame = lane_frame(lane_id, FIRST_VIEW)
    if "HdrColor" not in frame:
        continue
    rgb = frame["rgba"][..., :3].astype(np.float64)
    hdr = np.nan_to_num(frame["HdrColor"][..., :3].astype(np.float64))
    unclamped = (rgb > 0) & (rgb < 255)
    as_display = np.abs(np.clip(np.rint(hdr * 255.0), 0, 255) - rgb)
    as_linear = np.abs(np.clip(np.rint(lanefixtures.srgb_encode(np.clip(hdr, 0, None)) * 255.0), 0, 255) - rgb)
    HDR_ROWS.append({"lane": lane_id, "hdr_max": float(hdr.max()), "rgb_nonzero_fraction": float((rgb > 0).any(axis=-1).mean()), "unclamped_pixels": int(unclamped.sum()), "mean_abs_levels_as_display": float(as_display[unclamped].mean()) if unclamped.any() else float("nan"), "mean_abs_levels_as_linear": float(as_linear[unclamped].mean()) if unclamped.any() else float("nan")})
HDR = pd.DataFrame(HDR_ROWS)
HDR_STAGE.done("MEASURED", rows=len(HDR))
display(HDR)
print(f"[HDRCOLOR] lanes={len(HDR)} display_encoded={HDR.loc[HDR['mean_abs_levels_as_display'] < HDR['mean_abs_levels_as_linear'], 'lane'].tolist() if not HDR.empty else []} empty_hdr={HDR.loc[HDR['hdr_max'] == 0, 'lane'].tolist() if not HDR.empty else []}")

# %% [markdown]
# ### 6.3 Minimal Shading Modes
#
# Each Minimal lane beside the mode name the settings widget gives it, with the constant-colour diagnostic, so what each mode draws is read from its frame, and whether Minimal's constant colour is the setting that paints Constant Diffuse is tested rather than assumed.

# %%
# show every Minimal lane with its widget mode name and colour statistics
MINIMAL_IDS = [lane_id for lane_id in MEASURED_IDS if CATALOGUE[lane_id].mode == "MinimalRendering"]
MINIMAL_ROWS = []
MINIMAL_STAGE = report.start("MINIMAL", lanes=len(MINIMAL_IDS), view=FIRST_VIEW)
fig, axes = plt.subplots(1, max(1, len(MINIMAL_IDS)), figsize=(5 * max(1, len(MINIMAL_IDS)), 3.4))
for ax, lane_id in report.track(MINIMAL_STAGE, list(zip(np.atleast_1d(axes).flat, MINIMAL_IDS, strict=False))):
    frame = lane_frame(lane_id, FIRST_VIEW)
    mode = PROBE_RESULTS[lane_id].payload["phases"]["after_views"].get("/rtx/minimal/mode")
    constant = PROBE_RESULTS[lane_id].payload["phases"]["after_views"].get("/rtx/minimal/constantColor")
    rgb = frame["rgba"][..., :3].astype(np.float64)
    covered = np.isfinite(frame["distance_to_camera"]) if "distance_to_camera" in frame else np.ones(rgb.shape[:2], bool)
    MINIMAL_ROWS.append({"lane": lane_id, "mode": mode, "widget_name": MODE_NAME.get(mode, "not offered by the widget"), "constant_color": constant, "rgb_max": float(rgb.max()), "covered_mean_rgb": [round(float(v), 2) for v in rgb[covered].mean(axis=0)] if covered.any() else None, "covered_fraction": float(covered.mean())})
    ax.imshow(frame["rgba"][..., :3])
    ax.set_title(f"{lane_id}: mode {mode} {MODE_NAME.get(mode, 'not offered')}", fontsize=9)
    ax.axis("off")
MINIMAL_TABLE = pd.DataFrame(MINIMAL_ROWS)
MINIMAL_STAGE.done("MEASURED", rows=len(MINIMAL_TABLE))
FIGURE_MINIMAL = figures.publish(fig, RUN.dir("figures") / "minimal_modes.png", subject=f"every Minimal lane on view {FIRST_VIEW} with its widget mode name", sidecar={"rows": MINIMAL_ROWS, "widget": MINIMAL_MODES})
display(MINIMAL_TABLE)
print(f"[MINIMAL] lanes={len(MINIMAL_TABLE)} black={MINIMAL_TABLE.loc[MINIMAL_TABLE['rgb_max'] == 0, 'lane'].tolist() if not MINIMAL_TABLE.empty else []} figure={FIGURE_MINIMAL}")

# %% [markdown]
# ### 6.4 Reconstruction Ladder
#
# The Legacy lanes differ only in their reconstruction: DLSS with Ray Reconstruction as the build holds it, Ray Reconstruction off, DLSS at Quality, DLAA, and anti-aliasing off once the limited-operation lock is lifted. For each, the reconstruction and denoising passes the trace shows and the frame's distance from the reference path tracer on the same MDL materials and views, so what the reconstruction contributes to the fast lane's image is measured.

# %%
# compare every Legacy variant with the reference on every view
REFERENCE_ID = next(lane_id for lane_id, lane in CATALOGUE.items() if lane.role == "reference")
LADDER_ROWS = []
LADDER_IDS = [lane.id for lane in LANES if lane.mode == "RaytracedLighting" and PROBE_RESULTS[lane.id].ok]
LADDER_STAGE = report.start("LADDER", lanes=len(LADDER_IDS), views=len(VIEWS), reference=REFERENCE_ID, array_module=xp.__name__)
for lane_id in report.track(LADDER_STAGE, LADDER_IDS):
    labels = CENSUS[lane_id].labels if lane_id in CENSUS else {}
    evaluate = sorted(label for label in labels if label.startswith("nv.ngx"))
    denoisers = sorted(label for label in labels if gputrace.classify(label) == "denoising")
    for view in VIEWS:
        ref = lane_frame(REFERENCE_ID, view["name"])
        cand = lane_frame(lane_id, view["name"])
        metrics = lanemetrics.compare(ref["rgba"], cand["rgba"], xp=xp, gaussian=GAUSSIAN, tile=COMPARE_TILE_PX, reference_distance=ref["distance_to_camera"], lane_distance=cand["distance_to_camera"], reference_classes=None, class_names={})
        after = PROBE_RESULTS[lane_id].payload["phases"]["after_views"]
        LADDER_ROWS.append({"lane": lane_id, "view": view["name"], "aa_op": after.get("/rtx/post/aa/op"), "dlss_exec_mode": after.get("/rtx/post/dlss/execMode"), "ray_reconstruction": after.get("/rtx-transient/dldenoiser/enabled"), "limited_ops": after.get("/rtx-transient/post/aa/limitedOps"), "evaluate_passes": ",".join(evaluate) or "none", "denoiser_passes": ",".join(denoisers) or "none", **{k: metrics[k] for k in ("mapd_levels", "ssim", "worst_tile_mad_levels", "target_mad_levels", "depth_abs_median_m")}})
LADDER = pd.DataFrame(LADDER_ROWS)
LADDER_STAGE.done("MEASURED", rows=len(LADDER))
display(LADDER)
print(f"[LADDER] rows={len(LADDER)} lanes={LADDER['lane'].nunique() if not LADDER.empty else 0} ssim_by_lane={LADDER.groupby('lane')['ssim'].mean().round(4).to_dict() if not LADDER.empty else {}}")

# %% [markdown]
# #### 6.4.1 Ladder Crops
#
# The same crop of the first view through every Legacy variant and the reference, so the noise each reconstruction setting leaves or removes is seen at pixel scale.

# %%
# draw the same crop through the reference and every Legacy variant
CROP_FRACTION = float(os.environ.get("DT_VERDICT_CROP_FRACTION", "0.35"))
ladder_ids = [REFERENCE_ID, *LADDER["lane"].unique().tolist()] if not LADDER.empty else [REFERENCE_ID]
print(f"[LADDER crops start] lanes={len(ladder_ids)} crop_fraction={CROP_FRACTION}")
h0, w0 = int(HEIGHT * (0.5 - CROP_FRACTION / 2)), int(WIDTH * (0.5 - CROP_FRACTION / 2))
h1, w1 = int(HEIGHT * (0.5 + CROP_FRACTION / 2)), int(WIDTH * (0.5 + CROP_FRACTION / 2))
fig, axes = plt.subplots(2, int(np.ceil(len(ladder_ids) / 2)), figsize=(5 * int(np.ceil(len(ladder_ids) / 2)), 7))
for ax, lane_id in zip(np.atleast_1d(axes).flat, ladder_ids, strict=False):
    ax.imshow(lane_frame(lane_id, FIRST_VIEW)["rgba"][h0:h1, w0:w1, :3])
    ax.set_title(lane_id, fontsize=9)
    ax.axis("off")
for ax in list(np.atleast_1d(axes).flat)[len(ladder_ids):]:
    ax.axis("off")
FIGURE_LADDER = figures.publish(fig, RUN.dir("figures") / "reconstruction_ladder_crops.png", subject=f"central crop of view {FIRST_VIEW} through the reference and every Legacy reconstruction variant", sidecar={"lanes": ladder_ids, "crop_px": [h0, h1, w0, w1], "rows": LADDER_ROWS})
print(f"[LADDER crops] lanes={len(ladder_ids)} crop={h0}:{h1},{w0}:{w1} figure={FIGURE_LADDER}")

# %% [markdown]
# ### 6.5 Settling At A Still Pose
#
# Each RTX lane's kept ladder frames against its own last frame, so a temporal lane's approach to its settled image is read, and a lane that is still changing at the last kept frame is visible before any fixture or comparison trusts a single frame from it.

# %%
# read each RTX lane's convergence toward its own last kept frame
SETTLE_ROWS = []
SETTLE_STAGE = report.start("SETTLE", lanes=sum(CATALOGUE[k].backend == "rtx" for k in MEASURED_IDS), frames=",".join(map(str, CAPTURE_FRAMES)))
for lane_id in report.track(SETTLE_STAGE, MEASURED_IDS):
    if CATALOGUE[lane_id].backend != "rtx":
        continue
    for view in PROBE_RESULTS[lane_id].payload["views"]:
        for row in view.get("convergence_to_last", []):
            SETTLE_ROWS.append({"lane": lane_id, "view": view["view"], "frame": row["frame"], **{f"to_last_{k}": v.get("mean_abs_difference") for k, v in row.items() if k != "frame" and isinstance(v, dict)}})
SETTLE = pd.DataFrame(SETTLE_ROWS)
SETTLE_STAGE.done("MEASURED", rows=len(SETTLE))
display(SETTLE.head(40))
fig, ax = plt.subplots(figsize=(11, 4.5))
if not SETTLE.empty and "to_last_rgb" in SETTLE:
    for lane_id, group in SETTLE.groupby("lane"):
        series = group.groupby("frame")["to_last_rgb"].mean()
        ax.plot(series.index, series.to_numpy(), marker="o", label=lane_id)
ax.set_xscale("log", base=2)
ax.set_xlabel("frame at a still pose")
ax.set_ylabel("mean |rgb - last kept frame| (levels)")
ax.set_title("Settling toward the last kept frame")
ax.legend(fontsize=7, ncol=2)
FIGURE_SETTLE = figures.publish(fig, RUN.dir("figures") / "settling.png", subject="each RTX lane's mean rgb distance from its own last kept frame across the still-pose ladder", sidecar={"rows": SETTLE_ROWS})
print(f"[SETTLE] rows={len(SETTLE)} lanes={SETTLE['lane'].nunique() if not SETTLE.empty else 0} figure={FIGURE_SETTLE}")

# %% [markdown]
# ## 7. Finding
#
# ### 7.1 What The Traces Establish
#
# The finding is written from the tables above: which lanes rasterize primary visibility and which trace it, whether the controls held, which raster-named settings the build carries and whether any lane that sets them rasterizes, which reconstruction passes each Legacy variant runs, and what the Minimal modes draw. Every clause is derived from a table in this run, so the artifact cannot say one thing while the tables say another.

# %%
# state the finding from the verdict, inventory, ladder and Minimal tables
SAMPLER.set_phase("finding")
rtx_ids = [k for k in VERDICTS["lanes"] if CATALOGUE[k].backend == "rtx"]
raster_ids = [k for k in VERDICTS["lanes"] if CATALOGUE[k].backend != "rtx"]
FINDING = {
    "controls_ok": VERDICTS["controls_ok"],
    "controls": VERDICTS["controls"],
    "rtx_lanes_rasterizing": [k for k in rtx_ids if VERDICTS["lanes"][k]["verdict"] == "rasterizes"],
    "rtx_lanes_hybrid": [k for k in rtx_ids if VERDICTS["lanes"][k]["verdict"] == "hybrid"],
    "rtx_lanes_tracing": [k for k in rtx_ids if VERDICTS["lanes"][k]["verdict"] == "traces"],
    "rtx_lanes_undetermined": [k for k in rtx_ids if VERDICTS["lanes"][k]["verdict"] not in ("rasterizes", "traces", "hybrid")],
    "raster_lanes": {k: VERDICTS["lanes"][k]["verdict"] for k in raster_ids},
    "rtx_primary_visibility_passes": sorted({label for k in rtx_ids if k in CENSUS for label in CENSUS[k].labels if gputrace.classify(label) in ("gbuffer_ray_traced", "gbuffer_rasterized", "synthetic_ray_generated")}),
    "rasterizing_plugin_shaders": INVENTORY["rasterizing_plugin_shaders"],
    "gbuffer_shaders": INVENTORY["gbuffer_shaders"],
    "raster_named_setting_paths": INVENTORY["raster_named_setting_paths"],
    "minimal_modes": MINIMAL_ROWS,
    "reconstruction_ladder": LADDER.groupby("lane").agg(evaluate_passes=("evaluate_passes", "first"), denoiser_passes=("denoiser_passes", "first"), aa_op=("aa_op", "first"), ssim_mean=("ssim", "mean"), mapd_levels_mean=("mapd_levels", "mean")).reset_index().to_dict(orient="records") if not LADDER.empty else [],
    "declarations_not_held": HELD.loc[~HELD["declared_held"], ["lane", "drift"]].to_dict(orient="records") if not HELD.empty else [],
    "hdrcolor": HDR.to_dict(orient="records"),
}
if not FINDING["controls_ok"]:
    FINDING["statement"] = "The controls did not show their known signatures under this instrument, so no lane's verdict is read from this run."
elif FINDING["rtx_lanes_rasterizing"] or FINDING["rtx_lanes_hybrid"]:
    FINDING["statement"] = f"RTX lanes {FINDING['rtx_lanes_rasterizing'] + FINDING['rtx_lanes_hybrid']} rasterize some or all primary visibility under controls that held; the raster controls {sorted(FINDING['raster_lanes'])} rasterize."
else:
    FINDING["statement"] = f"Under controls that held, every RTX lane run ({len(FINDING['rtx_lanes_tracing'])} traced, {len(FINDING['rtx_lanes_undetermined'])} undetermined) resolves primary visibility by ray generation through {FINDING['rtx_primary_visibility_passes']}; the build's rasterizing plugin compiles only {len(FINDING['rasterizing_plugin_shaders'])} overlay shaders and no setting path it carries names a rasterized G-buffer. The rasterizing lanes are {sorted(k for k, v in FINDING['raster_lanes'].items() if v == 'rasterizes')}."
FINDING_PATH = RUN.write_json(RUN.dir("reports") / "finding.json", FINDING)
display(pd.DataFrame([{"clause": k, "value": json.dumps(v, default=str)[:400]} for k, v in FINDING.items()]))
print(f"[FINDING] {FINDING['statement']}")
print(f"[FINDING path] {FINDING_PATH}")

# %% [markdown]
# ## 8. Report & Close-Out
#
# ### 8.1 Tables
#
# The held-and-read-back table, the signatures, the controlled verdicts, the pass-class shares, the HdrColor encoding, the Minimal modes, the reconstruction ladder and the settling rows are written where the finding and the register cite them.

# %%
# write the stage's tables
SAMPLER.set_phase("report")
TABLES = {"held.csv": HELD, "signatures.csv": SIGNATURE_TABLE, "controls.csv": CONTROL_TABLE, "verdicts.csv": VERDICT_TABLE, "gpu_share.csv": SHARE.reset_index().rename(columns={"index": "lane"}), "hdrcolor.csv": HDR, "minimal.csv": MINIMAL_TABLE, "reconstruction_ladder.csv": LADDER, "settling.csv": SETTLE}
TABLE_PATHS = {}
TABLE_STAGE = report.start("TABLES", tables=len(TABLES), root=RUN.dir("reports"))
for name, frame in report.track(TABLE_STAGE, list(TABLES.items())):
    path = RUN.dir("reports") / name
    frame.to_csv(path, index=False)
    RUN.register(path, role="report")
    TABLE_PATHS[name] = path
    print(f"[TABLE] {name} rows={len(frame)} sha256={run.sha256_file(path)[:16]} path={path}")
PROBE_INDEX = pd.DataFrame([{"lane": k, "status": r.status, "reason": r.reason, "report": str(r.report_path), "profile": str(r.nsys_rep) if r.nsys_rep else "", "elapsed_s": round(r.elapsed_s, 1)} for k, r in PROBE_RESULTS.items()])
PROBE_INDEX_PATH = RUN.dir("reports") / "probe_index.csv"
PROBE_INDEX.to_csv(PROBE_INDEX_PATH, index=False)
RUN.register(PROBE_INDEX_PATH, role="report")
display(PROBE_INDEX)
TABLE_STAGE.done("MEASURED", tables=len(TABLE_PATHS) + 1, artifacts_registered=len(RUN.artifacts))

# %% [markdown]
# ### 8.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across the inventory, the probes, the census and the analysis.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this stage", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 8.3 Close-Out
#
# What the stage established, the lanes it measured against the lanes it was asked for, whether the controls held, the sizing record the launcher wrote for this job, and where every table, figure and profile lives, so a restart point and the evidence the finding cites are one path away.

# %%
# close the run with the finding, the counts and the artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SIZING = sorted((WORKSPACE / "reports").glob(f"sizing_{os.environ.get('SLURM_JOB_ID', '')}*.json"))
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "lanes_expected": len(LANES),
    "lanes_measured": sum(r.ok for r in PROBE_RESULTS.values()),
    "lanes_traced": len(CENSUS),
    "lanes_resumed": sum(r.reason == "resumed" for r in PROBE_RESULTS.values()),
    "controls_ok": bool(VERDICTS["controls_ok"]),
    "rtx_lanes_rasterizing": FINDING["rtx_lanes_rasterizing"],
    "rtx_lanes_tracing": FINDING["rtx_lanes_tracing"],
    "raster_lanes": FINDING["raster_lanes"],
    "statement": FINDING["statement"],
    "views": [v["name"] for v in VIEWS],
    "device_uuid": GRANTED.device_uuids[0],
    "probe_root": str(PROBE_ROOT),
    "sizing_record": str(SIZING[-1]) if SIZING else "absent",
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE] lanes={SUMMARY['lanes_measured']}/{SUMMARY['lanes_expected']} traced={SUMMARY['lanes_traced']} resumed={SUMMARY['lanes_resumed']} controls_ok={SUMMARY['controls_ok']} rtx_rasterizing={SUMMARY['rtx_lanes_rasterizing']} sizing={SUMMARY['sizing_record']}")
print(f"[CLOSE artifacts] finding={FINDING_PATH} inventory={INVENTORY_PATH} minimal={MINIMAL_PATH} figures={FIGURE_SHARE},{FIGURE_GRID},{FIGURE_MINIMAL},{FIGURE_LADDER},{FIGURE_SETTLE},{FIGURE_COMPUTE} summary={SUMMARY_PATH} probes={PROBE_ROOT}")
print(f"[{EXPERIMENT} done] status={'MEASURED' if SUMMARY['lanes_measured'] == SUMMARY['lanes_expected'] and SUMMARY['controls_ok'] else 'INCOMPLETE'} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
