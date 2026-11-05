# %% [markdown]
# # Render Throughput V1
#
# Render fidelity regression study, stage `render_throughput_v1`. This stage answers the compute question plan section 8.2 puts to Group 1: valid frames per GPU-hour, peak device memory, startup overhead and bytes per complete sensor sample, for the configurations the project actually proposes to run.
#
# Two halves. The first reads every retained capture report and render-baseline sidecar the project has already written and reduces them to one measured row per declared configuration, so the rates come from runs that happened rather than from a model of them. The second renders the proposed inspector sensor configuration on the current card beside a matched repeat of the retained validation configuration, because the MIG layout that carried the earlier timings retired on September 17 and a rate quoted across a device change is not a measurement.
#
# The output a reader wants is the booking envelope: for a job of a declared size, the GPU-hours it costs, the share of those hours startup consumes, and the bytes it lands on disk. Protocol `research/studies/render_fidelity_regression/protocols/render_throughput_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Retained Evidence](#3-retained-evidence)
# - [4. Throughput By Configuration](#4-throughput-by-configuration)
# - [5. Booking Envelope](#5-booking-envelope)
# - [6. Proposed Sensor Configuration](#6-proposed-sensor-configuration)
# - [7. Report & Close-Out](#7-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness, so a reviewer who can re-run any stage of this package can re-run this one.

# %%
# imports
import json  # sidecar and report parsing
import os  # environment knobs and attempt binding
import platform  # runtime identity for the provenance row
import sys  # interpreter identity
import time  # wall-clock for the notebook and each phase
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # throughput and envelope figures
import numpy as np  # array summaries
import pandas as pd  # evidence tables
from IPython.display import display  # dataframe display

import dtlib  # package root for the checkout location
from dtlib import allocation, cache, config, figures, perf, renderstage, report, run, telemetry, throughput  # harness

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "render_throughput_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# This notebook submits no job. The fresh capture runs as a container step inside the allocation reported here, so these slices are the ceiling the measurement works within, and the budget printed here is the number the capture asserts against before it starts.

# %%
# read the granted allocation and the live slice size from the site knobs
GRANTED = allocation.detect()
SHARD_ENV = allocation.read_shard_env()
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
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, gpu_stages_this_run=1)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt root `tools/allocate_attempt.py` allocated for this experiment and seeds every library that takes a seed from the project seed.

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
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], experiment=ATTEMPT["experiment"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell, so the final plot covers every phase rather than the rendering alone.

# %%
# start the compute sampler for the whole notebook, bound to the granted device
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid or 'host only'} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this stage uses, resolved from the common pipeline layer and this experiment's layer, then frozen. A reviewer changes any of them with a `DT_<NAME>` variable and re-runs; nothing below is written into a later cell.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
EVIDENCE_ROOTS = K("THROUGHPUT_EVIDENCE_ROOTS", "/data/shared/assets", config.as_str_list, test=K("THROUGHPUT_EVIDENCE_ROOTS_TEST", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2", config.as_str_list))
ENVELOPE_FRAMES = K("THROUGHPUT_ENVELOPE_FRAMES", "12,36,120,600", config.as_int_list, units="frames")
MIN_FRAMES = K("THROUGHPUT_MIN_FRAMES_PER_CONFIGURATION", 6, int, units="frames")
MEASURE_FRESH = K("THROUGHPUT_MEASURE_FRESH", True, config.as_bool, test=K("THROUGHPUT_MEASURE_FRESH_TEST", False, config.as_bool))
SOURCE_REPORT = K("THROUGHPUT_SOURCE_REPORT", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/validation_renders/mirror_specular/capture_report.json", config.as_path)
STAGE_PATH = K("THROUGHPUT_STAGE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda", config.as_path)
LIGHTING_VARIANT_PRIM = K("THROUGHPUT_LIGHTING_VARIANT_PRIM", "/World/Environment", note="the prim carrying the lighting preset variant set the retained views select; release_gate_v1 captured the retained set with the same prim")
FRESH_VIEWS = K("THROUGHPUT_FRESH_VIEWS", 12, int, test=K("THROUGHPUT_FRESH_VIEWS_TEST", 2, int), units="views")
MATCHED_WIDTH = K("THROUGHPUT_MATCHED_WIDTH", 1920, int, units="px")
MATCHED_HEIGHT = K("THROUGHPUT_MATCHED_HEIGHT", 1080, int, units="px")
SENSOR_WIDTH = K("THROUGHPUT_SENSOR_WIDTH", 2464, int, units="px")
SENSOR_HEIGHT = K("THROUGHPUT_SENSOR_HEIGHT", 2056, int, units="px")
TOTAL_SPP = K("THROUGHPUT_TOTAL_SPP", 128, int, test=K("THROUGHPUT_TOTAL_SPP_TEST", 16, int), units="samples")
ANNOTATORS = K("THROUGHPUT_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
REQUIRED_MIB = K("THROUGHPUT_REQUIRED_MIB", 17000, int, units="MiB")
CAPTURE_TIMEOUT_S = K("THROUGHPUT_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
STALL_WINDOW_S = K("THROUGHPUT_STALL_WINDOW_S", 900.0, float, units="s")
# the exposure contract the capture declares on both carb branches; the fresh views carry the retained calibrated time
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
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} measure_fresh={MEASURE_FRESH}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory tree under the attempt, so every table, figure and render this stage writes is registered against one run id a reader can attribute, and the scheduler job that produced them travels with it.

# %%
# open the run this stage writes through
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, subdirs=("renders",), resolved_config_yaml=K.to_yaml())
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')} shards={os.environ.get('SLURM_SHARDS_ON_NODE', '0')}")

# %% [markdown]
# ## 3. Retained Evidence
#
# ### 3.1 Discover Retained Reports
#
# Every capture report and render-baseline sidecar under the published asset tree, the retained records and the tracked archive. These are read-only trees; nothing in this section renders anything.

# %%
# find every retained report the reduction will read
SAMPLER.set_phase("discover")
stage = report.start("DISCOVER", roots=",".join(EVIDENCE_ROOTS), names=",".join(throughput.REPORT_NAMES))
REPORT_PATHS = throughput.discover([Path(root) for root in EVIDENCE_ROOTS])
stage.done("MEASURED", reports=len(REPORT_PATHS))

# %% [markdown]
# ### 3.2 Parse Reports & Set Aside The Unusable
#
# A report contributes a row only when it declares a frame size, a sample count and per-frame timing. Anything else is listed with the reason it was set aside, so the count of reports read and the count of reports used are both visible.

# %%
# parse every report, keeping the reason a report could not be used
SAMPLER.set_phase("parse")
stage = report.start("PARSE", reports=len(REPORT_PATHS))
RECORDS = []
for path in report.track(stage, REPORT_PATHS, total=len(REPORT_PATHS), every=100):
    RECORDS.append(throughput.read_report(path))
USABLE = [record for record in RECORDS if record["usable"]]
UNUSABLE = throughput.unusable_table(RECORDS)
display(UNUSABLE.groupby("reason", as_index=False).size().rename(columns={"size": "reports"}) if not UNUSABLE.empty else pd.DataFrame([{"reason": "none", "reports": 0}]))
stage.done("MEASURED", usable=len(USABLE), unusable=len(UNUSABLE))

# %% [markdown]
# ### 3.3 Frame Table
#
# One row per timed frame, carrying the configuration it was rendered under, the seconds it took to deliver and the bytes of the sample it produced. This is the table every rate below is computed from.

# %%
# reduce the parsed records to one row per timed frame
SAMPLER.set_phase("frames")
FRAMES = throughput.frame_table(USABLE)
display(FRAMES.head(8))
print(f"[FRAMES] rows={len(FRAMES):,} configurations={FRAMES['configuration'].nunique()} renderers={sorted(FRAMES['renderer'].unique())} span_s={FRAMES['view_total_s'].min():.3f} to {FRAMES['view_total_s'].max():.3f}")

# %% [markdown]
# ## 4. Throughput By Configuration
#
# ### 4.1 Measured Rates
#
# One row per declared configuration: the renderer lane read back at startup, the frame size, the sample count, the annotator bundle, and the four quantities section 8.2 asks for. A configuration with fewer than the configured minimum of timed frames is marked thin rather than dropped, because thin evidence is still evidence a reader should see.

# %%
# aggregate frames and their reports into one row per configuration
SAMPLER.set_phase("configurations")
stage = report.start("CONFIGURATIONS", minimum_frames=MIN_FRAMES)
CONFIGURATIONS = throughput.configuration_table(USABLE, FRAMES)
CONFIGURATIONS["evidence"] = np.where(CONFIGURATIONS["valid_frames"] >= MIN_FRAMES, "measured", "thin")
CONFIGURATIONS["sample_mib_declared"] = (CONFIGURATIONS["sample_bytes_declared_median"] / (1024 * 1024)).round(2)
display(CONFIGURATIONS.drop(columns=["sample_bytes_on_disk_median"]))
stage.done("MEASURED", configurations=len(CONFIGURATIONS), measured=int((CONFIGURATIONS["evidence"] == "measured").sum()), thin=int((CONFIGURATIONS["evidence"] == "thin").sum()))

# %% [markdown]
# ### 4.2 Frames Per GPU-Hour Against Frame Size
#
# The steady-state rate against the pixels each frame carries, one point per configuration, sized by how many frames back it. The reference lane is the only lane on the plot because it is the only lane any retained report records.

# %%
# plot the measured steady-state rate against frame size
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for renderer, group in CONFIGURATIONS.groupby("renderer"):
    axes[0].scatter(group["width"] * group["height"] / 1e6, group["frames_per_gpu_hour_steady"], s=np.clip(group["valid_frames"], 10, 300), alpha=0.7, label=renderer)
axes[0].set_xlabel("frame size (megapixels)")
axes[0].set_ylabel("valid frames per GPU-hour, steady state")
axes[0].set_yscale("log")
axes[0].set_title("Measured rate against frame size")
axes[0].legend(loc="best")
axes[0].grid(alpha=0.3)
measured = CONFIGURATIONS[CONFIGURATIONS["evidence"] == "measured"]
axes[1].barh(measured["configuration"].str.replace("PathTracing_", "", regex=False).str.slice(0, 44), measured["s_per_frame_median"], color="tab:blue", alpha=0.8)
axes[1].set_xlabel("seconds per delivered frame, median")
axes[1].set_title("Cost of one frame by configuration")
axes[1].grid(alpha=0.3, axis="x")
fig.tight_layout()
FIGURE_RATE = figures.publish(fig, RUN.dir("figures") / "throughput_rate.png", subject="measured steady-state frames per GPU-hour against frame size, and the cost of one delivered frame per configuration", sidecar={"configurations": CONFIGURATIONS.to_dict(orient="records"), "frames_counted": int(len(FRAMES)), "evidence": "retained capture reports and render-baseline sidecars"})
FASTEST, SLOWEST = measured.iloc[measured["s_per_frame_median"].argmin()], measured.iloc[measured["s_per_frame_median"].argmax()]
print(f"[FIGURE rate] path={FIGURE_RATE} configurations={len(CONFIGURATIONS)} measured_rows={len(measured)} thin_rows={int((CONFIGURATIONS['evidence'] == 'thin').sum())}")
print(f"[RATE span] cheapest={FASTEST['configuration']} s_per_frame={FASTEST['s_per_frame_median']} dearest={SLOWEST['configuration']} s_per_frame={SLOWEST['s_per_frame_median']}")

# %% [markdown]
# ### 4.3 Startup Overhead
#
# Startup is Kit reaching its first usable frame, the stage opening and the shader warm-up, and it is paid once per job rather than once per frame. A short job pays a large share of its wall-clock for it, which is the argument for batching views into one allocation instead of scheduling one render per job.

# %%
# decompose the startup overhead every configuration paid
SAMPLER.set_phase("startup")
STARTUP = pd.DataFrame([{
    "configuration": record["configuration"].key,
    "report": record["path"],
    "kit_startup_s": round(record["startup_s"], 2),
    "stage_load_s": round(record["stage_load_s"], 2),
    "warmup_s": round(record["warmup_s"], 2),
    "total_s": round(record["startup_s"] + record["stage_load_s"] + record["warmup_s"], 2),
    "frames": len(record["frames"]),
} for record in USABLE if record["startup_s"] > 0])
display(STARTUP.groupby("configuration", as_index=False).agg(reports=("report", "count"), kit_startup_s=("kit_startup_s", "median"), stage_load_s=("stage_load_s", "median"), warmup_s=("warmup_s", "median"), total_s=("total_s", "median")).round(2))
print(f"[STARTUP] reports={len(STARTUP)} median_total_s={STARTUP['total_s'].median():.1f} p95_total_s={STARTUP['total_s'].quantile(0.95):.1f} max_total_s={STARTUP['total_s'].max():.1f}")

# %% [markdown]
# ### 4.4 Bytes Per Complete Sensor Sample
#
# One complete sample is every annotator buffer of one frame plus the label map that makes the segmentation readable. The declared figure is the array payload a consumer reads; the on-disk figure adds the encoded previews the capture writes beside it. A generation plan multiplies the declared figure by its frame count.

# %%
# report the sample size each configuration produces
SAMPLE_SIZE = CONFIGURATIONS[["configuration", "annotators", "width", "height", "valid_frames", "sample_bytes_declared_median", "sample_bytes_on_disk_median"]].copy()
SAMPLE_SIZE["declared_mib"] = (SAMPLE_SIZE["sample_bytes_declared_median"] / (1024 * 1024)).round(2)
SAMPLE_SIZE["on_disk_mib"] = (SAMPLE_SIZE["sample_bytes_on_disk_median"] / (1024 * 1024)).round(2)
SAMPLE_SIZE["bytes_per_megapixel"] = (SAMPLE_SIZE["sample_bytes_declared_median"] / (SAMPLE_SIZE["width"] * SAMPLE_SIZE["height"] / 1e6)).round(0)
display(SAMPLE_SIZE.drop(columns=["sample_bytes_declared_median", "sample_bytes_on_disk_median"]))
print(f"[SAMPLE SIZE] configurations={len(SAMPLE_SIZE)} largest_mib={SAMPLE_SIZE['declared_mib'].max():.2f} smallest_mib={SAMPLE_SIZE['declared_mib'].min():.2f}")

# %% [markdown]
# ## 5. Booking Envelope
#
# ### 5.1 GPU-Hours By Job Size
#
# What a job of a declared size costs, with startup amortised across the frames it renders. This is the table a recurring window is booked from: pick the configuration, pick the frame count, read the hours and the storage.

# %%
# compute the booking envelope for every measured configuration
SAMPLER.set_phase("envelope")
stage = report.start("ENVELOPE", sizes=",".join(str(size) for size in ENVELOPE_FRAMES))
ENVELOPE = throughput.job_envelope(CONFIGURATIONS[CONFIGURATIONS["evidence"] == "measured"], frame_counts=tuple(ENVELOPE_FRAMES))
display(ENVELOPE)
stage.done("MEASURED", rows=len(ENVELOPE), configurations=ENVELOPE["configuration"].nunique())

# %% [markdown]
# ### 5.2 Startup Share Against Job Size
#
# The same envelope read as a warning: below roughly a hundred frames a reference-lane job spends a visible share of its allocation reaching its first frame, so a window booked in small pieces buys fewer frames than the same hours booked in one.

# %%
# plot how the startup share falls as a job grows
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for name, group in ENVELOPE.groupby("configuration"):
    label = name.replace("PathTracing_", "")[:40]
    axes[0].plot(group["frames"], group["startup_share"], marker="o", label=label)
    axes[1].plot(group["frames"], group["frames_per_gpu_hour"], marker="o", label=label)
axes[0].set_xscale("log")
axes[0].set_xlabel("frames in one job")
axes[0].set_ylabel("startup share of wall-clock")
axes[0].set_title("Startup amortisation")
axes[0].grid(alpha=0.3)
axes[1].set_xscale("log")
axes[1].set_xlabel("frames in one job")
axes[1].set_ylabel("delivered frames per GPU-hour")
axes[1].set_title("Delivered rate including startup")
axes[1].grid(alpha=0.3)
axes[1].legend(loc="best", fontsize=7)
fig.tight_layout()
FIGURE_ENVELOPE = figures.publish(fig, RUN.dir("figures") / "throughput_envelope.png", subject="the share of a job's wall-clock that startup consumes, and the delivered rate including it, against the number of frames in one job", sidecar={"sizes": list(ENVELOPE_FRAMES), "envelope": ENVELOPE.to_dict(orient="records")})
SMALLEST, LARGEST = ENVELOPE[ENVELOPE["frames"] == min(ENVELOPE_FRAMES)], ENVELOPE[ENVELOPE["frames"] == max(ENVELOPE_FRAMES)]
print(f"[FIGURE envelope] path={FIGURE_ENVELOPE} rows={len(ENVELOPE)} sizes={sorted(set(ENVELOPE['frames']))}")
print(f"[ENVELOPE span] at {min(ENVELOPE_FRAMES)} frames startup_share={SMALLEST['startup_share'].max():.3f} delivered={SMALLEST['frames_per_gpu_hour'].min():,.1f}/h; at {max(ENVELOPE_FRAMES)} frames startup_share={LARGEST['startup_share'].max():.3f} delivered={LARGEST['frames_per_gpu_hour'].min():,.1f}/h")

# %% [markdown]
# ## 6. Proposed Sensor Configuration
#
# ### 6.1 Views, Stage & Sizing Record
#
# The fresh measurement renders the published release scene through the views the retained validation set used, at their recorded variant and calibrated exposure, so the only difference between the matched repeat and the retained numbers is the card. The proposed configuration then repeats those views at the inspector camera resolution the Benchmark interface publishes.

# %%
# read the retained views back and write the sizing record the capture is sized from
SAMPLER.set_phase("sizing")
stage = report.start("SIZING", source=str(SOURCE_REPORT), stage_path=str(STAGE_PATH), required_mib=REQUIRED_MIB, granted_mib=GRANTED.budget_mib)
SOURCE_PAYLOAD = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
RETAINED_VIEWS = [{
    "name": capture["view"],
    "position": capture["position"],
    "look_at": capture["look_at"],
    **({"up": capture["up"]} if capture.get("up") else {}),
    **({"variant": capture["variant"]} if capture.get("variant") else {}),
    "exposure_time_s": capture["exposure"]["exposure_time_s"],
} for capture in SOURCE_PAYLOAD["captures"][:FRESH_VIEWS]]
RETAINED_MEDIAN_S = float(np.median([capture["timing"]["view_total_s"] for capture in SOURCE_PAYLOAD["captures"]]))
RETAINED_PEAK_DELTA_MIB = float(SOURCE_PAYLOAD["memory_peak"]["peak_delta_since_start_mib"])
PIXEL_RATIO = (SENSOR_WIDTH * SENSOR_HEIGHT) / (MATCHED_WIDTH * MATCHED_HEIGHT)
display(pd.DataFrame(RETAINED_VIEWS)[["name", "exposure_time_s"]])
print(f"[SIZING] views={len(RETAINED_VIEWS)} retained_median_s={RETAINED_MEDIAN_S:.3f} retained_peak_delta_mib={RETAINED_PEAK_DELTA_MIB:,.0f} pixel_ratio={PIXEL_RATIO:.2f} expected_sensor_s={RETAINED_MEDIAN_S * PIXEL_RATIO:.2f}")
stage.done("MEASURED", views=len(RETAINED_VIEWS), pixel_ratio=round(PIXEL_RATIO, 3))

# %% [markdown]
# ### 6.2 Budget Assertion
#
# The capture asserts the configured budget before it renders. A shortfall blocks this section and reports the deficit; it never reduces the frame, the sample count or the view list to fit.

# %%
# refuse the fresh capture when the allocation cannot carry it
BUDGET_OK = bool(GRANTED.in_allocation and GRANTED.device_uuids and GRANTED.budget_mib >= REQUIRED_MIB)
BUDGET_REASON = "" if BUDGET_OK else f"granted {GRANTED.budget_mib} MiB against required {REQUIRED_MIB} MiB with {len(GRANTED.device_uuids)} device(s) in allocation={GRANTED.in_allocation}"
FRESH_REQUESTED = bool(MEASURE_FRESH and BUDGET_OK)
print(f"[BUDGET] required_mib={REQUIRED_MIB} granted_mib={GRANTED.budget_mib} slices={GRANTED.shards} ok={BUDGET_OK} measure_fresh={MEASURE_FRESH} will_render={FRESH_REQUESTED} reason={BUDGET_REASON or 'none'}")

# %% [markdown]
# ### 6.3 Paired Capture
#
# Two captures in one allocation: the matched repeat at the retained frame size, then the proposed sensor frame. Both run through the same capture contract, the same annotator bundle, the same sample count and the same views, so the difference between their rows is the frame size and nothing else.

# %%
# render both configurations as container steps inside this allocation
SAMPLER.set_phase("capture")
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
FRESH_RESULTS = {}
FRESH_PLAN = {
    "matched_1080p": {"width": MATCHED_WIDTH, "height": MATCHED_HEIGHT},
    "proposed_sensor": {"width": SENSOR_WIDTH, "height": SENSOR_HEIGHT},
}
if not FRESH_REQUESTED:
    report.blocked("FRESH CAPTURE", BUDGET_REASON or "THROUGHPUT_MEASURE_FRESH is false", required_mib=REQUIRED_MIB, granted_mib=GRANTED.budget_mib)
else:
    for index, (name, shape) in enumerate(FRESH_PLAN.items(), start=1):
        stage = report.start(f"CAPTURE {name}", px=f"{shape['width']}x{shape['height']}", views=len(RETAINED_VIEWS), total_spp=TOTAL_SPP, stall_window_s=STALL_WINDOW_S)
        stage.step(configuration=f"{index}/{len(FRESH_PLAN)}", expected_s=round(RETAINED_MEDIAN_S * (shape["width"] * shape["height"]) / (MATCHED_WIDTH * MATCHED_HEIGHT) * len(RETAINED_VIEWS), 1))
        result = renderstage.capture(
            name=name,
            render_category="controlled_variation",
            stage_path=STAGE_PATH,
            views=RETAINED_VIEWS,
            out_dir=RUN.dir("renders") / name,
            log_path=ATTEMPT_ROOT / "logs" / f"capture_{name}.log",
            width=shape["width"],
            height=shape["height"],
            total_spp=TOTAL_SPP,
            knobs=K.values(),
            exposure_mode="fixed",
            exposure_time_s=float(RETAINED_VIEWS[0]["exposure_time_s"]),
            annotators=ANNOTATORS,
            timeout_s=CAPTURE_TIMEOUT_S,
            cache=CACHE,
            extra_flags=["--variant-prim", LIGHTING_VARIANT_PRIM] if any("variant" in view for view in RETAINED_VIEWS) else None,
        )
        FRESH_RESULTS[name] = result
        stage.done(result.status, out_dir=str(result.out_dir), elapsed_s=round(result.elapsed_s, 1), reason=result.reason or "none")
print(f"[FRESH] requested={FRESH_REQUESTED} captures={len(FRESH_RESULTS)} ok={[name for name, res in FRESH_RESULTS.items() if res.ok]} failed={[name for name, res in FRESH_RESULTS.items() if not res.ok]}")

# %% [markdown]
# ### 6.4 Fresh Rows Beside The Retained Row
#
# The fresh reports are read back through the same reduction as the retained evidence, so a reader compares like with like. The matched repeat answers whether the retained rate still holds on the current card; the sensor row is the number G1-27 needs for its cost envelope.

# %%
# reduce the fresh reports through the same path as the retained evidence
SAMPLER.set_phase("fresh_reduce")
FRESH_RECORDS = [throughput.read_report(result.report_path) for result in FRESH_RESULTS.values() if result.ok and Path(result.report_path).exists()]
if FRESH_RECORDS:
    FRESH_FRAMES = throughput.frame_table(FRESH_RECORDS)
    FRESH_TABLE = throughput.configuration_table(FRESH_RECORDS, FRESH_FRAMES)
    FRESH_TABLE["measured_on"] = GRANTED.device_uuids[0] if GRANTED.device_uuids else "unmeasured"
    display(FRESH_TABLE)
    FRESH_ENVELOPE = throughput.job_envelope(FRESH_TABLE, frame_counts=tuple(ENVELOPE_FRAMES))
    display(FRESH_ENVELOPE)
else:
    FRESH_FRAMES = pd.DataFrame()
    FRESH_TABLE = pd.DataFrame()
    FRESH_ENVELOPE = pd.DataFrame()
    print("[FRESH ROWS] none; this run reports the retained half alone and names why above")
print(f"[FRESH ROWS] configurations={len(FRESH_TABLE)} frames={len(FRESH_FRAMES)} retained_median_s={RETAINED_MEDIAN_S:.3f}")

# %% [markdown]
# ## 7. Report & Close-Out
#
# ### 7.1 Report Table
#
# The four quantities section 8.2 asks for, one row per configuration, retained and fresh together, each row carrying the evidence path it was read from. This table is the artifact the report and any booking cite.

# %%
# assemble and write the report table
SAMPLER.set_phase("report")
REPORT_TABLE = pd.concat([CONFIGURATIONS.assign(origin="retained"), FRESH_TABLE.assign(origin="fresh")], ignore_index=True) if not FRESH_TABLE.empty else CONFIGURATIONS.assign(origin="retained")
REPORT_COLUMNS = ["origin", "configuration", "renderer", "width", "height", "total_spp", "annotators", "reports", "valid_frames", "s_per_frame_median", "frames_per_gpu_hour_steady", "startup_overhead_s_median", "peak_device_used_mib_max", "peak_delta_mib_max", "sample_bytes_declared_median"]
REPORT_TABLE = REPORT_TABLE[[column for column in REPORT_COLUMNS if column in REPORT_TABLE.columns]]
display(REPORT_TABLE)
REPORT_PATH = RUN.dir("reports") / "render_throughput_v1.csv"
REPORT_TABLE.to_csv(REPORT_PATH, index=False)
RUN.register(REPORT_PATH, role="report")
ENVELOPE_PATH = RUN.dir("reports") / "render_throughput_envelope.csv"
ENVELOPE_OUT = pd.concat([ENVELOPE.assign(origin="retained"), FRESH_ENVELOPE.assign(origin="fresh")], ignore_index=True) if not FRESH_ENVELOPE.empty else ENVELOPE.assign(origin="retained")
ENVELOPE_OUT.to_csv(ENVELOPE_PATH, index=False)
RUN.register(ENVELOPE_PATH, role="report")
FRAMES_PATH = RUN.dir("tables") / "render_throughput_frames.parquet"
FRAMES.to_parquet(FRAMES_PATH, index=False)
RUN.register(FRAMES_PATH, role="table")
print(f"[REPORT] table={REPORT_PATH} rows={len(REPORT_TABLE)} envelope={ENVELOPE_PATH} frames={FRAMES_PATH} sha_table={run.sha256_file(REPORT_PATH)[:16]}")

# %% [markdown]
# ### 7.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase of this run, from discovery through the fresh capture.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this run", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 7.3 Close-Out
#
# The run states what it measured, what it could not measure and why, and where the artifacts a reader cites are.

# %%
# close the run with the headline numbers and the artifact paths
HEADLINE = REPORT_TABLE.sort_values("valid_frames", ascending=False).head(1).to_dict("records")[0]
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "reports_read": len(REPORT_PATHS),
    "reports_used": len(USABLE),
    "configurations": len(REPORT_TABLE),
    "fresh_configurations": len(FRESH_TABLE),
    "fresh_requested": FRESH_REQUESTED,
    "fresh_blocker": BUDGET_REASON or "none",
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent",
    "budget_mib": GRANTED.budget_mib,
    "peak_gpu_mib_sampled": round(SAMPLER.peak_gpu_mib(), 1),
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE] run_mode={RUN_MODE} configurations={len(REPORT_TABLE)} reports_read={len(REPORT_PATHS)} reports_used={len(USABLE)} fresh={len(FRESH_TABLE)}")
print(f"[CLOSE headline] configuration={HEADLINE['configuration']} frames_per_gpu_hour={HEADLINE['frames_per_gpu_hour_steady']} s_per_frame={HEADLINE['s_per_frame_median']} startup_s={HEADLINE['startup_overhead_s_median']} peak_mib={HEADLINE['peak_device_used_mib_max']} sample_bytes={HEADLINE['sample_bytes_declared_median']:,}")
print(f"[CLOSE artifacts] table={REPORT_PATH} envelope={ENVELOPE_PATH} frames={FRAMES_PATH} figures={FIGURE_RATE},{FIGURE_ENVELOPE},{FIGURE_COMPUTE} telemetry={TELEMETRY_PATH}")
print(f"[CLOSE elapsed] notebook_s={ELAPSED_S:,.1f} attempt={ATTEMPT['attempt_id']} run_id={RUN.run_id} summary={SUMMARY_PATH} config_sha256={CONFIG_HASH[:16]}")
print(f"[{EXPERIMENT} done] status={'MEASURED' if len(REPORT_TABLE) else 'BLOCKED'} green={bool(len(REPORT_TABLE))} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
