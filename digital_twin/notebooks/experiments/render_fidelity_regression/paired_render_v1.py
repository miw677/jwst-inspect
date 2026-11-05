# %% [markdown]
# # Paired Render V1
#
# Render fidelity regression study, stage `paired_render_v1`. This stage answers the open register item on render-mode naming and produces the paired evidence G1-18 and G1-27 consume.
#
# The register asks whether the fast lane rasterizes. The pipeline could not answer it because the Kit contract declared one renderer, so this stage makes the lane a knob, probes every mode the build offers, and renders the same views through the fast lane, the real-time path tracer and the reference under identical cameras, seeds, exposure, materials and hardware.
#
# The probe runs the reference path tracer through the same tests as the candidates. That control is the point: a lane that ignores the sample knobs and repeats itself byte for byte means nothing until the same tests are seen on a renderer known to accumulate. Protocol `research/studies/render_fidelity_regression/protocols/paired_render_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Mode Probe](#3-mode-probe)
# - [4. Finding](#4-finding)
# - [5. Paired Render](#5-paired-render)
# - [6. Lane Comparison](#6-lane-comparison)
# - [7. Report & Close-Out](#7-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness, the same ones every render stage in this package starts from.

# %%
# imports
import json  # sidecar and report parsing
import os  # environment knobs and attempt binding
import platform  # runtime identity for the provenance row
import sys  # interpreter identity
import time  # wall-clock for the stage and each phase
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # probe and comparison figures
import numpy as np  # frame arrays and differences
import pandas as pd  # evidence tables
from IPython.display import display  # dataframe display

import dtlib  # package root for the checkout location
from dtlib import allocation, cache, config, figures, kitcontract, perf, regression, renderstage, report, run, telemetry  # harness

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "paired_render_v1"
STUDY = "render_fidelity_regression"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# Every probe and every capture runs as a container step inside the allocation reported here, so every lane is measured on one device and the hardware half of "same hardware on every lane" is satisfied by construction.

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
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The stage binds to the attempt `tools/allocate_attempt.py` allocated for it and seeds every library that takes a seed from the project seed, so the repeat tests and every lane start from one seed.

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
# Compute sampling starts here and runs to the close-out cell, so the final plot covers the probe and every lane.

# %%
# start the compute sampler for the whole stage
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid or 'host only'} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable this stage uses, resolved from the common pipeline layer and this experiment's layer, then frozen. The fast lane is one knob, and the same value reaches every Kit contract and sidecar this stage writes. The real-time path tracer renders beside it as a second candidate lane, so both fast modes are timed and compared in one allocation rather than across jobs.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
STAGE_PATH = K("PAIRED_STAGE", "/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda", config.as_path)
SOURCE_REPORT = K("PAIRED_SOURCE_REPORT", "/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/mirror_specular/capture_report.json", config.as_path)
PAIRED_VIEWS = K("PAIRED_VIEWS", 12, int, test=K("PAIRED_VIEWS_TEST", 2, int), units="views")
PAIRED_WIDTH = K("PAIRED_WIDTH", 1920, int, units="px")
PAIRED_HEIGHT = K("PAIRED_HEIGHT", 1080, int, units="px")
PAIRED_TOTAL_SPP = K("PAIRED_TOTAL_SPP", 128, int, test=K("PAIRED_TOTAL_SPP_TEST", 16, int), units="samples")
PAIRED_ANNOTATORS = K("PAIRED_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
PROBE_MODES = K("PROBE_MODES", "RaytracedLighting,RealTimePathTracing,PathTracing", config.as_str_list, test=K("PROBE_MODES_TEST", "PathTracing", config.as_str_list))
PROBE_SPP_LADDER = K("PROBE_SPP_LADDER", "1,128", config.as_int_list, units="samples")
PROBE_LAUNCH_SPP_LADDER = K("PROBE_LAUNCH_SPP_LADDER", "1,128", config.as_int_list, test=K("PROBE_LAUNCH_SPP_LADDER_TEST", "1", config.as_int_list), units="samples")
PROBE_FLAG_VARIANTS = K("PROBE_FLAG_VARIANTS", "default,rt_disabled", config.as_str_list, test=K("PROBE_FLAG_VARIANTS_TEST", "default", config.as_str_list))
PROBE_FLAG_VARIANT_MODES = K("PROBE_FLAG_VARIANT_MODES", "RaytracedLighting", config.as_str_list)
PROBE_REQUIRE_HONOURED = K("PROBE_REQUIRE_HONOURED", True, config.as_bool, note="refuse the moment a requested mode is not held, so a substituted lane is never measured as if it were the mode asked for; false only for a diagnostic sweep that means to record substitutions")
PROBE_SUBSTITUTION_VARIANTS = K("PROBE_SUBSTITUTION_VARIANTS", "rt_disabled", config.as_str_list)
PROBE_REPEATS = K("PROBE_REPEATS", 3, int, units="frames")
PROBE_WIDTH = K("PROBE_WIDTH", 1920, int, units="px")
PROBE_HEIGHT = K("PROBE_HEIGHT", 1080, int, units="px")
FAST_RENDER_MODE = K("PAIRED_FAST_RENDER_MODE", "RaytracedLighting")
COMPARE_MODES = K("PAIRED_COMPARE_MODES", "RealTimePathTracing", config.as_str_list)
REQUIRED_MIB = K("PAIRED_REQUIRED_MIB", 17000, int, units="MiB")
TIMEOUT_S = K("PAIRED_TIMEOUT_S", 7200.0, float, units="s")
STALL_WINDOW_S = K("PAIRED_STALL_WINDOW_S", 900.0, float, units="s")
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
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} fast_lane={FAST_RENDER_MODE} reference={kitcontract.REFERENCE_RENDERER} probe_modes={','.join(PROBE_MODES)}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory tree under the attempt, so the probe sidecars, every lane and the comparison are registered against one run id a reader can attribute.

# %%
# open the run this stage writes through
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, subdirs=("probes", "renders"), resolved_config_yaml=K.to_yaml())
CACHE = cache.Cache(WORKSPACE / "cache", enabled=CACHE_ENABLED)
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')} cache_enabled={CACHE_ENABLED}")

# %% [markdown]
# ### 2.2 Views & Budget
#
# The views come from the retained validation set with their recorded variants and calibrated exposure, so every lane and the published set share cameras. The stage asserts its budget before it renders and blocks with the deficit rather than reducing the frame, the sample count or the view list.

# %%
# read the retained views back and assert the budget every lane needs
SOURCE_PAYLOAD = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
VIEWS = [{
    "name": capture["view"],
    "position": capture["position"],
    "look_at": capture["look_at"],
    **({"up": capture["up"]} if capture.get("up") else {}),
    **({"variant": capture["variant"]} if capture.get("variant") else {}),
    "exposure_time_s": capture["exposure"]["exposure_time_s"],
} for capture in SOURCE_PAYLOAD["captures"][:PAIRED_VIEWS]]
BUDGET_OK = bool(GRANTED.in_allocation and GRANTED.device_uuids and GRANTED.budget_mib >= REQUIRED_MIB)
BUDGET_REASON = "" if BUDGET_OK else f"granted {GRANTED.budget_mib} MiB against required {REQUIRED_MIB} MiB with {len(GRANTED.device_uuids)} device(s) in allocation={GRANTED.in_allocation}"
display(pd.DataFrame(VIEWS)[["name", "exposure_time_s"]])
print(f"[VIEWS] count={len(VIEWS)} source={SOURCE_REPORT} exposure_s={VIEWS[0]['exposure_time_s']}")
print(f"[BUDGET] required_mib={REQUIRED_MIB} granted_mib={GRANTED.budget_mib} slices={GRANTED.shards} ok={BUDGET_OK} reason={BUDGET_REASON or 'none'}")

# %% [markdown]
# ## 3. Mode Probe
#
# ### 3.1 Every Mode Through The Same Tests
#
# One probe per mode: request it at startup on both carb branches, read back what the build holds, sweep the path-tracing sample knobs across the ladder, then render the same frame several times without changing anything. The reference path tracer runs the identical tests as the control.
#
# A flag variant named in `PROBE_SUBSTITUTION_VARIANTS` declares a setting that may withdraw the mode, so its probe records what the build substitutes instead of refusing; every other probe refuses the moment its mode is not held. Probes of one mode share one shader cache, so the first probe of a mode on a fresh cache carries that mode's shader compile and the later ones start warm. The compile comes after Kit start-up, in whichever of the stage's settle updates and the first frames renders first, so the table carries Kit start-up, the stage load, the first frame and the whole probe side by side.

# %%
# probe every declared mode, the reference among them as the control
SAMPLER.set_phase("probe")
PROBE_RESULTS = {}
if not BUDGET_OK:
    report.blocked("MODE PROBE", BUDGET_REASON, required_mib=REQUIRED_MIB, granted_mib=GRANTED.budget_mib)
else:
    # the flag variants sweep only the mode under test; the other modes are probed once each as controls
    VARIANT_SETTINGS = {"default": {}, "rt_disabled": {"/persistent/rtx/modes/rt/enabled": False}, "rt_enabled": {"/persistent/rtx/modes/rt/enabled": True}}
    PROBE_PLAN = [
        (mode, launch_spp, variant)
        for mode in PROBE_MODES
        for launch_spp in PROBE_LAUNCH_SPP_LADDER
        for variant in (PROBE_FLAG_VARIANTS if mode in PROBE_FLAG_VARIANT_MODES else PROBE_FLAG_VARIANTS[:1])
        if variant in VARIANT_SETTINGS
    ]
    for index, (mode, launch_spp, variant) in enumerate(PROBE_PLAN, start=1):
        stage = report.start(f"PROBE {mode} launch_spp={launch_spp} variant={variant}", px=f"{PROBE_WIDTH}x{PROBE_HEIGHT}", launch_spp=launch_spp, variant=variant, declared=",".join(VARIANT_SETTINGS[variant]) or "none", ladder=",".join(str(rung) for rung in PROBE_SPP_LADDER), repeats=PROBE_REPEATS, stall_window_s=STALL_WINDOW_S)
        stage.step(probe=f"{index}/{len(PROBE_PLAN)}", requested=mode, launch_spp=launch_spp, variant=variant)
        result = renderstage.probe_rendermode(
            name=f"{mode.lower()}_launch{launch_spp:04d}_{variant}",
            stage_path=STAGE_PATH,
            out_dir=RUN.dir("probes") / f"{mode.lower()}_launch{launch_spp:04d}_{variant}",
            log_path=ATTEMPT_ROOT / "logs" / f"probe_{mode.lower()}_launch{launch_spp:04d}_{variant}.log",
            mode=mode,
            width=PROBE_WIDTH,
            height=PROBE_HEIGHT,
            spp_ladder=tuple(PROBE_SPP_LADDER),
            repeats=PROBE_REPEATS,
            knobs=K.values(),
            exposure_time_s=float(VIEWS[0]["exposure_time_s"]),
            timeout_s=TIMEOUT_S,
            samples_per_pixel_per_frame=int(launch_spp),
            launch_settings=VARIANT_SETTINGS[variant],
            require_honoured=PROBE_REQUIRE_HONOURED and variant not in PROBE_SUBSTITUTION_VARIANTS,
            fast_render_mode=FAST_RENDER_MODE,
            cache=CACHE,
            cache_name=f"rendermode_probe_{mode.lower()}",
        )
        PROBE_RESULTS[(mode, int(launch_spp), variant)] = result
        stage.done(result.status, honoured=result.report.get("honoured_mode", "unknown"), reason=result.reason or "none")
print(f"[PROBE] probes={len(PROBE_RESULTS)} measured={[f'{m}@{spp}/{v}' for (m, spp, v), r in PROBE_RESULTS.items() if r.ok]} failed={[f'{m}@{spp}/{v}' for (m, spp, v), r in PROBE_RESULTS.items() if not r.ok]}")

# %% [markdown]
# ### 3.2 What Each Mode Did
#
# Four observations per mode: whether the build held the mode it was asked for, whether the sample knobs changed the bytes, whether the per-frame cost moved with the sample count, and whether repeated identical frames came back identical.

# %%
# reduce every probe sidecar, refusals included, to one row
RT_FLAG = kitcontract.RT_MODE_ENABLED_PATH
SPP_KNOBS = ("/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp")
CLAMP_KNOB = "/rtx/pathtracing/clampSpp"
PROBE_COLUMNS = ["requested", "launch_spp", "variant", "flag_present", "flag_held", "status", "reason", "honoured", "mode_honoured", "held_after_binding", "bindings", "kit_startup_s", "stage_load_s", "first_frame_s", "probe_elapsed_s", "sample_knobs_present", "clamp_spp_before", "clamp_spp_at_top_rung", "bytes_changed_with_spp", "max_abs_difference", "s_per_frame_low_spp", "s_per_frame_high_spp", "s_per_frame_median", "cost_ratio_high_over_low", "repeats_identical"]


def binding_trail(payload):
    """Name each binding surface the probe called and the render mode the live branch held after it."""
    return "; ".join(f"{entry['surface']}->{entry.get('rendermode_after')}" for entry in payload.get("binding_attempts", [])) or "none"


PROBE_ROWS = []
PROBE_REDUCE = report.start("PROBE ROWS", modes=len(PROBE_RESULTS))
for (mode, launch_spp, variant), result in report.track(PROBE_REDUCE, list(PROBE_RESULTS.items()), total=len(PROBE_RESULTS)):
    payload = result.report
    readback = payload.get("launch_settings_readback", {})
    common = {
        "requested": mode,
        "launch_spp": launch_spp,
        "variant": variant,
        "flag_present": readback.get(RT_FLAG) is not None,
        "flag_held": readback.get(RT_FLAG),
        "status": result.status,
        "honoured": payload.get("honoured_mode"),
        "held_after_binding": payload.get("rendermode_after_binding"),
        "bindings": binding_trail(payload),
        "kit_startup_s": (payload.get("kit") or {}).get("startup_s"),
        "stage_load_s": payload.get("stage_load_s"),
        "first_frame_s": (payload.get("warmup_frames") or [{}])[0].get("s_per_frame"),
        "probe_elapsed_s": payload.get("elapsed_s"),
    }
    if not result.ok:
        PROBE_ROWS.append({**common, "reason": result.reason})
        continue
    ladder = payload["sample_ladder"]
    response = payload["sample_response"]
    cheap, dear = ladder[0], ladder[-1]
    PROBE_ROWS.append({
        **common,
        "mode_honoured": payload["mode_honoured"],
        "sample_knobs_present": all(response["knob_paths_present"].get(path, False) for path in SPP_KNOBS),
        "clamp_spp_before": response.get("knob_state_before", {}).get(CLAMP_KNOB),
        "clamp_spp_at_top_rung": dear.get("applied", {}).get(CLAMP_KNOB),
        "bytes_changed_with_spp": not response.get("identical_bytes", False),
        "max_abs_difference": round(float(response.get("max_abs_difference", 0.0)), 3),
        "s_per_frame_low_spp": cheap["s_per_frame"],
        "s_per_frame_high_spp": dear["s_per_frame"],
        "s_per_frame_median": round(float(np.median([entry["s_per_frame"] for entry in ladder])), 4),
        "cost_ratio_high_over_low": round(dear["s_per_frame"] / cheap["s_per_frame"], 3) if cheap["s_per_frame"] else None,
        "repeats_identical": payload["repeats_identical"],
    })
PROBE_TABLE = pd.DataFrame(PROBE_ROWS, columns=PROBE_COLUMNS)
PROBE_REDUCE.done("MEASURED", rows=len(PROBE_TABLE))
display(PROBE_TABLE)
print(f"[PROBE rows] probes={len(PROBE_TABLE)} honoured={int(PROBE_TABLE['mode_honoured'].fillna(False).astype(bool).sum())} substituted={int((PROBE_TABLE['held_after_binding'].notna() & PROBE_TABLE['held_after_binding'].ne(PROBE_TABLE['requested'])).sum())} rows_with_a_reason={int((~PROBE_TABLE['status'].isin(['MEASURED', 'CACHED'])).sum())}")
print(f"[PROBE startup] {', '.join(f'{r.requested}@{r.launch_spp}/{r.variant}: kit {r.kit_startup_s}s stage {r.stage_load_s}s first frame {r.first_frame_s}s probe {r.probe_elapsed_s}s' for r in PROBE_TABLE.itertuples())}")

# %% [markdown]
# ### 3.3 The Tests Beside Each Other
#
# The sample-knob response and the repeat behaviour of every mode on one pair of axes, the reference among them. A lane that rasterizes sits at zero difference and a flat cost ratio; a lane that accumulates does not.

# %%
# plot the two discriminating tests across every probe that measured, one bar per mode, launch rung and variant
MEASURED_PROBES = PROBE_TABLE[PROBE_TABLE["status"].isin(["MEASURED", "CACHED"])].copy()
MEASURED_PROBES["label"] = [f"{row.requested}@{row.launch_spp}/{row.variant}" for row in MEASURED_PROBES.itertuples()]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
if not MEASURED_PROBES.empty:
    axes[0].bar(MEASURED_PROBES["label"], MEASURED_PROBES["max_abs_difference"], color="tab:blue", alpha=0.8)
    axes[0].tick_params(axis="x", rotation=60, labelsize=7)
    axes[0].set_ylabel("max pixel difference across the sample ladder")
    axes[0].set_title("Response to the path-tracing sample knobs")
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(MEASURED_PROBES["label"], MEASURED_PROBES["cost_ratio_high_over_low"].astype(float), color="tab:orange", alpha=0.8)
    axes[1].tick_params(axis="x", rotation=60, labelsize=7)
    axes[1].axhline(1.0, color="black", linewidth=1)
    axes[1].set_ylabel("per-frame cost, high samples over low")
    axes[1].set_title("Does the sample count cost anything")
    axes[1].grid(alpha=0.3, axis="y")
fig.tight_layout()
FIGURE_PROBE = figures.publish(fig, RUN.dir("figures") / "mode_probe.png", subject="how each probed render mode responded to the path-tracing sample knobs in bytes and in per-frame cost, the reference path tracer among them as the control", sidecar={"probes": PROBE_TABLE.to_dict(orient="records"), "ladder": list(PROBE_SPP_LADDER), "repeats": PROBE_REPEATS})
print(f"[FIGURE probe] path={FIGURE_PROBE} modes_plotted={len(MEASURED_PROBES)} ladder={list(PROBE_SPP_LADDER)}")
print(f"[PROBE span] inert_to_samples={sorted(MEASURED_PROBES.loc[~MEASURED_PROBES['bytes_changed_with_spp'].astype(bool), 'label']) if not MEASURED_PROBES.empty else []} responds={sorted(MEASURED_PROBES.loc[MEASURED_PROBES['bytes_changed_with_spp'].astype(bool), 'label']) if not MEASURED_PROBES.empty else []}")

# %% [markdown]
# ## 4. Finding
#
# ### 4.1 What Sample Cost Says
#
# The launch sample count is the control this pipeline's samples travel through, so the per-frame cost at each launch rung is set beside the runtime knobs the register names. A lane that accumulates would pay for the higher rung and a lane drawing one image per frame would not; the reference is the control that shows which signature an accumulating renderer actually has on this build. Only probes of the lane as the study runs it (the default flag variant) enter the cost comparison. With a single rung there is no ratio to read, and the table says so rather than reporting one.

# %%
# reduce the launch ladder to one cost signature per mode, from the default-variant probes only
DEFAULT_PROBES = MEASURED_PROBES[MEASURED_PROBES["variant"] == "default"]
LAUNCH_ROWS = []
LAUNCH_STAGE = report.start("LAUNCH COST", modes=int(DEFAULT_PROBES["requested"].nunique()) if not DEFAULT_PROBES.empty else 0, rungs=len(PROBE_LAUNCH_SPP_LADDER))
for mode in report.track(LAUNCH_STAGE, sorted(DEFAULT_PROBES["requested"].unique()) if not DEFAULT_PROBES.empty else []):
    rungs = DEFAULT_PROBES[DEFAULT_PROBES["requested"] == mode].sort_values("launch_spp")
    cheap, dear = rungs.iloc[0], rungs.iloc[-1]
    two_rungs = int(dear["launch_spp"]) > int(cheap["launch_spp"])
    LAUNCH_ROWS.append({
        "requested": mode,
        "honoured": dear["honoured"],
        "low_launch_spp": int(cheap["launch_spp"]),
        "high_launch_spp": int(dear["launch_spp"]),
        "s_per_frame_low": cheap["s_per_frame_median"],
        "s_per_frame_high": dear["s_per_frame_median"],
        "launch_cost_ratio": round(dear["s_per_frame_median"] / cheap["s_per_frame_median"], 3) if two_rungs and cheap["s_per_frame_median"] else None,
    })
LAUNCH_STAGE.done("MEASURED", rows=len(LAUNCH_ROWS))
LAUNCH = pd.DataFrame(LAUNCH_ROWS, columns=["requested", "honoured", "low_launch_spp", "high_launch_spp", "s_per_frame_low", "s_per_frame_high", "launch_cost_ratio"])
display(LAUNCH)
LAUNCH_RATIOS = {row.requested: row.launch_cost_ratio for row in LAUNCH.itertuples()}
print(f"[LAUNCH COST] modes={len(LAUNCH)} rungs={list(PROBE_LAUNCH_SPP_LADDER)} ratios={LAUNCH_RATIOS}")

# %% [markdown]
# ### 4.2 What The Probe Establishes
#
# The register asks for a finding that states rasterizes or does not. Each test is read at each launch rung: it discriminates only where the reference and a held candidate behave differently under it. The finding records which tests did, and every clause of what stays undetermined is written from the measured tables, so the artifact cannot say one thing while the tables beside it say another.

# %%
# state the finding from the default-variant probes, each clause derived from the tables above
REFERENCE = kitcontract.REFERENCE_RENDERER
HELD = DEFAULT_PROBES[DEFAULT_PROBES["mode_honoured"].fillna(False).astype(bool)] if not DEFAULT_PROBES.empty else DEFAULT_PROBES


def split_by_rung(column):
    """Per launch rung, the reference's reading of one test and each held candidate's."""
    return {
        int(launch_spp): {"reference": bool(group.loc[group["requested"] == REFERENCE, column].iloc[0]), "candidates": {row.requested: bool(getattr(row, column)) for row in group[group["requested"] != REFERENCE].itertuples()}}
        for launch_spp, group in HELD.groupby("launch_spp")
        if (group["requested"] == REFERENCE).any()
    }


RUNTIME_BY_RUNG = split_by_rung("bytes_changed_with_spp")
REPEATS_BY_RUNG = split_by_rung("repeats_identical")
RUNTIME_DISCRIMINATES = any(value != entry["reference"] for entry in RUNTIME_BY_RUNG.values() for value in entry["candidates"].values())
REPEATS_DISCRIMINATE = any(value != entry["reference"] for entry in REPEATS_BY_RUNG.values() for value in entry["candidates"].values())
REFERENCE_RATIO = LAUNCH_RATIOS.get(REFERENCE)
CANDIDATE_RATIOS = {mode: ratio for mode, ratio in LAUNCH_RATIOS.items() if mode != REFERENCE and ratio is not None}
# an accumulating reference would pay more for the higher launch rung than every lane that draws one image per frame
LAUNCH_DISCRIMINATES = bool(REFERENCE_RATIO is not None and CANDIDATE_RATIOS and all(ratio < REFERENCE_RATIO for ratio in CANDIDATE_RATIOS.values()))


def rung_text(by_rung, moved, still):
    """Describe one test's reading at each launch rung in words."""
    return "; ".join(f"at launch {rung} the reference {moved if entry['reference'] else still} and " + ", ".join(f"{mode} {moved if value else still}" for mode, value in entry["candidates"].items()) for rung, entry in sorted(by_rung.items())) or "no rung carried both the reference and a held candidate"


UNDETERMINED = []
if not RUNTIME_DISCRIMINATES:
    UNDETERMINED.append("the runtime sample knobs do not separate a candidate from the reference: " + rung_text(RUNTIME_BY_RUNG, "changed its bytes", "kept its bytes"))
if not REPEATS_DISCRIMINATE:
    UNDETERMINED.append("repeated identical frames do not separate them either: " + rung_text(REPEATS_BY_RUNG, "repeated byte for byte", "differed between repeats"))
if REFERENCE_RATIO is None:
    UNDETERMINED.append(f"launch-time sample cost is not measured, because the launch ladder {list(PROBE_LAUNCH_SPP_LADDER)} has a single rung")
elif not LAUNCH_DISCRIMINATES:
    UNDETERMINED.append(f"launch-time sample cost does not mark the accumulating lane: the reference's per-frame cost changes by a ratio of {REFERENCE_RATIO} from launch {min(PROBE_LAUNCH_SPP_LADDER)} to {max(PROBE_LAUNCH_SPP_LADDER)}, against {', '.join(f'{mode} {ratio}' for mode, ratio in CANDIDATE_RATIOS.items())}")
UNDETERMINED.append("neither test the register specifies can separate a rasterizer from a path tracer drawing one sample per pixel without accumulation, because both would ignore the sample controls and repeat themselves")
FINDING = {
    "launch_cost_ratios": LAUNCH_RATIOS,
    "reference_launch_cost_ratio": REFERENCE_RATIO,
    "runtime_knobs_by_rung": RUNTIME_BY_RUNG,
    "repeats_identical_by_rung": REPEATS_BY_RUNG,
    "runtime_knobs_discriminated": RUNTIME_DISCRIMINATES,
    "repeats_discriminated": REPEATS_DISCRIMINATE,
    "launch_cost_discriminated": LAUNCH_DISCRIMINATES,
    "candidates_probed": int(DEFAULT_PROBES["requested"].ne(REFERENCE).sum()) if not DEFAULT_PROBES.empty else 0,
    "candidates_honoured": int(HELD["requested"].ne(REFERENCE).sum()) if not HELD.empty else 0,
    "separates_from_reference": bool(RUNTIME_DISCRIMINATES or REPEATS_DISCRIMINATE or LAUNCH_DISCRIMINATES),
    "separates_rasterizer_from_one_sample_path_tracer": False,
    "undetermined_because": UNDETERMINED,
    "comparison_label": "fast-renderer-to-reference-renderer",
    "fast_lane_declared": FAST_RENDER_MODE,
    "reference_lane": REFERENCE,
}
display(pd.DataFrame([{key: (json.dumps(value) if isinstance(value, dict | list) else value) for key, value in FINDING.items()}]).T.rename(columns={0: "value"}))
FINDING_PATH = RUN.write_json(RUN.dir("reports") / "rendermode_finding.json", FINDING, role="report")
print(f"[FINDING] runtime_discriminated={RUNTIME_DISCRIMINATES} repeats_discriminated={REPEATS_DISCRIMINATE} launch_discriminated={LAUNCH_DISCRIMINATES} separates_from_reference={FINDING['separates_from_reference']} label={FINDING['comparison_label']} path={FINDING_PATH}")
print("\n".join(f"[FINDING undetermined] {clause}" for clause in UNDETERMINED))

# %% [markdown]
# ## 5. Paired Render
#
# ### 5.1 Every Lane, Same Everything Else
#
# The fast lane, the real-time path tracer and the reference render the same views in the same order, at the same frame size, sample count, annotator bundle, calibrated exposure, materials and stage, inside one allocation on one device. Every sidecar records the lane it was rendered in and the fast lane the study declares. A probe that refused or failed means a lane the build would not confirm, so the paired render is blocked rather than measuring it.

# %%
# render the declared views through every lane, unless a probe refused
SAMPLER.set_phase("paired")
LANES = {"fast": FAST_RENDER_MODE, **{f"compare_{mode.lower()}": mode for mode in COMPARE_MODES if mode not in (FAST_RENDER_MODE, REFERENCE)}, "reference": REFERENCE}
PROBES_NOT_MEASURED = [f"{m}@{spp}/{v}" for (m, spp, v), r in PROBE_RESULTS.items() if not r.ok]
LANE_RESULTS = {}
if not BUDGET_OK:
    report.blocked("PAIRED RENDER", BUDGET_REASON, required_mib=REQUIRED_MIB, granted_mib=GRANTED.budget_mib)
elif PROBES_NOT_MEASURED:
    report.blocked("PAIRED RENDER", f"{len(PROBES_NOT_MEASURED)} probe(s) refused or failed: {PROBES_NOT_MEASURED}; no lane renders after a probe the build would not confirm", lanes=len(LANES))
else:
    for index, (lane, mode) in enumerate(LANES.items(), start=1):
        stage = report.start(f"CAPTURE {lane}", mode=mode, px=f"{PAIRED_WIDTH}x{PAIRED_HEIGHT}", views=len(VIEWS), total_spp=PAIRED_TOTAL_SPP, stall_window_s=STALL_WINDOW_S)
        stage.step(lane=f"{index}/{len(LANES)}", mode=mode)
        result = renderstage.capture(
            name=lane,
            render_category="controlled_variation",
            stage_path=STAGE_PATH,
            views=VIEWS,
            out_dir=RUN.dir("renders") / lane,
            log_path=ATTEMPT_ROOT / "logs" / f"capture_{lane}.log",
            width=PAIRED_WIDTH,
            height=PAIRED_HEIGHT,
            total_spp=PAIRED_TOTAL_SPP,
            knobs=K.values(),
            exposure_mode="fixed",
            exposure_time_s=float(VIEWS[0]["exposure_time_s"]),
            annotators=PAIRED_ANNOTATORS,
            renderer=mode,
            fast_render_mode=FAST_RENDER_MODE,
            timeout_s=TIMEOUT_S,
            cache=CACHE,
        )
        LANE_RESULTS[lane] = result
        stage.done(result.status, mode=mode, views=result.report.get("views", 0), elapsed_s=round(result.elapsed_s, 1), reason=result.reason or "none")
LANE_LABELS = {lane: (result.report.get("captures") or [{}])[0].get("fast_render_mode", "absent") for lane, result in LANE_RESULTS.items() if result.ok}
print(f"[PAIRED] lanes={len(LANE_RESULTS)}/{len(LANES)} ok={[lane for lane, res in LANE_RESULTS.items() if res.ok]} failed={[lane for lane, res in LANE_RESULTS.items() if not res.ok]} declared_fast_lane_in_sidecars={LANE_LABELS}")

# %% [markdown]
# ## 6. Lane Comparison
#
# ### 6.1 Cost And Appearance Per View
#
# For every view rendered on a candidate lane and on the reference: what each cost, in delivered-frame time, renderer time and buffer-write time, and how far apart the two images are. Delivered-frame time carries work outside the renderer, so renderer time is the nearer measure of the lane itself, and both are read beside the census of section 6.2, since another process on the card slows either. The difference is taken over the three colour channels with alpha premultiplied, as `dtlib.regression` defines it for G1-18, and expressed in eight-bit levels. It is the quantity G1-27 attributes to declared render and sensor changes, and the cost ratio is what a paired evaluation pays. The first view is also the exposure calibration view, rendered right after the exposure probe at the same pose, so its renderer time is read separately.

# %%
# compare every candidate lane with the reference, view by view
SAMPLER.set_phase("compare")
CALIBRATION_VIEW = VIEWS[0]["name"]
PAIR_ROWS = []
if LANE_RESULTS and all(result.ok for result in LANE_RESULTS.values()) and len(LANE_RESULTS) == len(LANES):
    captures = {lane: {c["view"]: c for c in result.report["captures"]} for lane, result in LANE_RESULTS.items()}
    shared = sorted(set.intersection(*(set(views) for views in captures.values())))
    COMPARE = report.start("COMPARE VIEWS", lanes=len(LANES) - 1, views=len(shared))
    for lane, view in report.track(COMPARE, [(lane, view) for lane in LANES if lane != "reference" for view in shared], total=(len(LANES) - 1) * len(shared)):
        candidate, reference = captures[lane][view], captures["reference"][view]
        # the rgb buffer is rgba; the constant alpha channel would dilute a four-channel mean by a quarter
        candidate_rgb = np.rint(regression.flatten(np.load(LANE_RESULTS[lane].out_dir / candidate["buffers"]["rgb"]["path"])).astype(np.float64) * 255.0)
        reference_rgb = np.rint(regression.flatten(np.load(LANE_RESULTS["reference"].out_dir / reference["buffers"]["rgb"]["path"])).astype(np.float64) * 255.0)
        delta = np.abs(candidate_rgb - reference_rgb)
        PAIR_ROWS.append({
            "lane": lane,
            "mode": LANES[lane],
            "view": view,
            "calibration_view": view == CALIBRATION_VIEW,
            "lane_s": round(candidate["timing"]["view_total_s"], 3),
            "reference_s": round(reference["timing"]["view_total_s"], 3),
            "lane_render_s": round(candidate["timing"]["render_s"], 3),
            "reference_render_s": round(reference["timing"]["render_s"], 3),
            "lane_write_s": round(candidate["timing"]["write_s"], 3),
            "reference_write_s": round(reference["timing"]["write_s"], 3),
            "speedup": round(reference["timing"]["view_total_s"] / candidate["timing"]["view_total_s"], 3) if candidate["timing"]["view_total_s"] else None,
            "mean_abs_difference": round(float(delta.mean()), 3),
            "max_abs_difference": round(float(delta.max()), 3),
            "changed_pixel_fraction": round(float((delta.max(axis=-1) > 0).mean()), 4),
        })
    COMPARE.done("MEASURED", rows=len(PAIR_ROWS))
else:
    report.blocked("LANE COMPARISON", "not every lane rendered", lanes=len(LANE_RESULTS), expected=len(LANES))
PAIRS = pd.DataFrame(PAIR_ROWS)
display(PAIRS if not PAIRS.empty else pd.DataFrame([{"view": "none", "reason": "not every lane rendered"}]))
print(f"[PAIRS] rows={len(PAIRS)} lanes={sorted(PAIRS['lane'].unique()) if not PAIRS.empty else []} calibration_view={CALIBRATION_VIEW}")

# %% [markdown]
# ### 6.2 Each Lane Against The Reference
#
# One row per candidate lane: its median cost, its median speedup and its median difference from the reference, over every view and again without the calibration view. Each lane also carries a census of the compute processes the device listed beside its frames: its own capture process, this notebook's kernel, and any other process, which is another job's and makes that lane's cost a shared-card reading. The two fast modes are timed in the same job, which two separate jobs could not do, but their costs compare as lane properties only when the census lists the same other processes beside both; `census_matched` records whether it did.

# %%
# summarise each candidate lane, census what shared the card beside each lane, and set the two fast modes side by side
KERNEL_PID = os.getpid()


def lane_census(result):
    """The capture's own pid and every other compute pid the device listed beside a lane's frames."""
    readings = [capture.get("device_memory") or {} for capture in result.report.get("captures", [])]
    readings = [reading for reading in readings if reading.get("measured")]
    own = {entry["pid"] for reading in readings for entry in reading.get("processes", []) if reading.get("attribution") == "pid" and abs(entry["used_mib"] - float(reading.get("process_mib") or -1)) < 1e-6}
    listed = {entry["pid"] for reading in readings for entry in reading.get("processes", [])}
    return {"frames_read": len(readings), "own_pids": sorted(own), "foreign_pids": sorted(listed - own - {KERNEL_PID}), "max_processes": max((len(reading.get("processes", [])) for reading in readings), default=0)}


CENSUS = {lane: lane_census(result) for lane, result in LANE_RESULTS.items() if result.ok}
for lane, census in CENSUS.items():
    print(f"[LANE census] {lane} frames={census['frames_read']} own={census['own_pids']} kernel={KERNEL_PID} foreign={census['foreign_pids'] or 'none'} max_processes={census['max_processes']}")
LANE_ROWS = []
LANE_GROUPS = list(PAIRS.groupby("lane", sort=False)) if not PAIRS.empty else []
LANE_STAGE = report.start("LANE SUMMARY", lanes=len(LANE_GROUPS))
for lane, group in report.track(LANE_STAGE, LANE_GROUPS, total=len(LANE_GROUPS)):
    rest = group[~group["calibration_view"]]
    LANE_ROWS.append({
        "lane": lane,
        "mode": group["mode"].iloc[0],
        "views": len(group),
        "median_lane_s": round(float(group["lane_s"].median()), 4),
        "median_reference_s": round(float(group["reference_s"].median()), 4),
        "median_speedup": round(float(group["speedup"].median()), 3),
        "median_mean_abs_difference": round(float(group["mean_abs_difference"].median()), 3),
        "median_changed_pixel_fraction": round(float(group["changed_pixel_fraction"].median()), 4),
        "median_speedup_without_calibration_view": round(float(rest["speedup"].median()), 3) if not rest.empty else None,
        "median_lane_render_s": round(float(group["lane_render_s"].median()), 4),
        "median_reference_render_s": round(float(group["reference_render_s"].median()), 4),
        "median_render_speedup_without_calibration_view": round(float((rest["reference_render_s"] / rest["lane_render_s"]).median()), 2) if not rest.empty else None,
        "median_lane_write_s": round(float(group["lane_write_s"].median()), 4),
        "max_lane_write_s": round(float(group["lane_write_s"].max()), 4),
        "median_reference_write_s": round(float(group["reference_write_s"].median()), 4),
        "calibration_view_lane_render_s": float(group.loc[group["calibration_view"], "lane_render_s"].iloc[0]) if group["calibration_view"].any() else None,
        "calibration_view_reference_render_s": float(group.loc[group["calibration_view"], "reference_render_s"].iloc[0]) if group["calibration_view"].any() else None,
        "other_views_reference_render_s_median": round(float(rest["reference_render_s"].median()), 4) if not rest.empty else None,
        "foreign_pids": CENSUS.get(lane, {}).get("foreign_pids"),
        "reference_foreign_pids": CENSUS.get("reference", {}).get("foreign_pids"),
    })
LANE_STAGE.done("MEASURED", rows=len(LANE_ROWS))
LANE_SUMMARY = pd.DataFrame(LANE_ROWS)
display(LANE_SUMMARY if not LANE_SUMMARY.empty else pd.DataFrame([{"lane": "none"}]))
FAST_VS_COMPARE = {}
if not PAIRS.empty and len(LANE_SUMMARY) > 1:
    by_lane = {lane: group.set_index("view") for lane, group in PAIRS.groupby("lane")}
    other = next(lane for lane in by_lane if lane != "fast")
    ratio = (by_lane["fast"]["lane_s"] / by_lane[other]["lane_s"]).dropna()
    render_ratio = (by_lane["fast"]["lane_render_s"] / by_lane[other]["lane_render_s"]).dropna()
    FAST_VS_COMPARE = {"fast": LANES["fast"], "other": LANES[other], "views": int(len(ratio)), "median_fast_over_other_s": round(float(ratio.median()), 3), "views_fast_slower": int((ratio > 1).sum()), "median_fast_over_other_render_s": round(float(render_ratio.median()), 3), "views_fast_slower_in_render": int((render_ratio > 1).sum()),
                       "fast_foreign_pids": CENSUS.get("fast", {}).get("foreign_pids"), "other_foreign_pids": CENSUS.get(other, {}).get("foreign_pids"),
                       "census_matched": CENSUS.get("fast", {}).get("foreign_pids") == CENSUS.get(other, {}).get("foreign_pids")}
for row in LANE_ROWS:
    print(f"[LANE] {row['lane']} mode={row['mode']} median_s={row['median_lane_s']} reference_s={row['median_reference_s']} speedup={row['median_speedup']} (without calibration view {row['median_speedup_without_calibration_view']}) render_s={row['median_lane_render_s']} reference_render_s={row['median_reference_render_s']} render_speedup_without_calibration_view={row['median_render_speedup_without_calibration_view']} write_s={row['median_lane_write_s']} (max {row['max_lane_write_s']}, reference {row['median_reference_write_s']}) difference={row['median_mean_abs_difference']} changed={row['median_changed_pixel_fraction']}")
print(f"[LANE same job] {FAST_VS_COMPARE or 'one candidate lane only'}")

# %% [markdown]
# ### 6.3 The Difference, Seen
#
# The per-view cost of every lane and the per-view appearance difference of each candidate from the reference, so a reviewer reads the trade each fast lane offers rather than being told about it.

# %%
# plot the per-view cost of every lane and each candidate's difference from the reference
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
if not PAIRS.empty:
    views = sorted(PAIRS["view"].unique(), key=[view["name"] for view in VIEWS].index)
    positions = np.arange(len(views))
    candidates = list(PAIRS["lane"].unique())
    width = 0.8 / (len(candidates) + 1)
    reference_s = PAIRS[PAIRS["lane"] == candidates[0]].set_index("view").loc[views, "reference_s"]
    for offset, lane in enumerate(candidates):
        group = PAIRS[PAIRS["lane"] == lane].set_index("view").loc[views]
        axes[0].bar(positions + (offset - len(candidates) / 2) * width, group["lane_s"], width=width, label=f"{lane} ({LANES[lane]})", alpha=0.85)
        axes[1].bar(positions + (offset - (len(candidates) - 1) / 2) * width, group["mean_abs_difference"], width=width, label=f"{lane} against the reference", alpha=0.85)
    axes[0].bar(positions + (len(candidates) / 2) * width, reference_s, width=width, label=f"reference ({REFERENCE})", alpha=0.85)
    for axis, ylabel, title in ((axes[0], "seconds per delivered frame", "Cost per view by lane"), (axes[1], "mean absolute pixel difference", "Appearance difference from the reference")):
        axis.set_xticks(positions, views, rotation=60, ha="right", fontsize=7)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.legend(loc="best", fontsize=8)
        axis.grid(alpha=0.3, axis="y")
fig.tight_layout()
FIGURE_PAIRS = figures.publish(fig, RUN.dir("figures") / "paired_lanes.png", subject="per-view cost on every lane and each candidate lane's per-view appearance difference from the reference, on identical cameras, exposure, materials and hardware", sidecar={"pairs": PAIRS.to_dict(orient="records"), "lanes": LANE_SUMMARY.to_dict(orient="records"), "same_job": FAST_VS_COMPARE, "fast_lane": FAST_RENDER_MODE, "reference_lane": REFERENCE})
print(f"[FIGURE pairs] path={FIGURE_PAIRS} rows={len(PAIRS)} lanes={list(LANES.values())}")
print(f"[PAIR span] speedup_min={PAIRS['speedup'].min() if not PAIRS.empty else 'none'} speedup_max={PAIRS['speedup'].max() if not PAIRS.empty else 'none'} difference_max={PAIRS['max_abs_difference'].max() if not PAIRS.empty else 'none'}")

# %% [markdown]
# ## 7. Report & Close-Out
#
# ### 7.1 Tables
#
# The probe rows, the launch cost, the finding, the per-view comparison and the per-lane summary are written where the report and the register entry cite them.

# %%
# write the stage's tables
SAMPLER.set_phase("report")
PROBE_PATH = RUN.dir("reports") / "mode_probe.csv"
PROBE_TABLE.to_csv(PROBE_PATH, index=False)
RUN.register(PROBE_PATH, role="report")
PAIRS_PATH = RUN.dir("reports") / "paired_views.csv"
PAIRS.to_csv(PAIRS_PATH, index=False)
RUN.register(PAIRS_PATH, role="report")
LANES_PATH = RUN.dir("reports") / "paired_lanes.csv"
LANE_SUMMARY.to_csv(LANES_PATH, index=False)
RUN.register(LANES_PATH, role="report")
LAUNCH_PATH = RUN.dir("reports") / "launch_cost.csv"
LAUNCH.to_csv(LAUNCH_PATH, index=False)
RUN.register(LAUNCH_PATH, role="report")
print(f"[TABLES] probe={PROBE_PATH} rows={len(PROBE_TABLE)} pairs={PAIRS_PATH} rows={len(PAIRS)} lanes={LANES_PATH} rows={len(LANE_SUMMARY)} launch={LAUNCH_PATH} rows={len(LAUNCH)} finding={FINDING_PATH}")
print(f"[TABLES sha] probe={run.sha256_file(PROBE_PATH)[:16]} pairs={run.sha256_file(PAIRS_PATH)[:16]} lanes={run.sha256_file(LANES_PATH)[:16]} launch={run.sha256_file(LAUNCH_PATH)[:16]} artifacts_registered={len(RUN.artifacts)}")

# %% [markdown]
# ### 7.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across the probe and every lane.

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
# What the stage established, what it left undetermined, and where the evidence the register entry cites lives.

# %%
# close the run with the finding and the artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "modes_probed": len(PROBE_RESULTS),
    "probes_measured": len([r for r in PROBE_RESULTS.values() if r.ok]),
    "probes_failed": len([r for r in PROBE_RESULTS.values() if not r.ok]),
    "probes_substituted": int((PROBE_TABLE["held_after_binding"].notna() & PROBE_TABLE["held_after_binding"].ne(PROBE_TABLE["requested"])).sum()),
    "lanes_expected": len(LANES),
    "lanes_rendered": len([lane for lane, result in LANE_RESULTS.items() if result.ok]),
    "lanes": LANES,
    "views": len(VIEWS),
    "fast_lane": FAST_RENDER_MODE,
    "reference_lane": REFERENCE,
    "fast_lane_in_sidecars": LANE_LABELS,
    "fast_over_other_same_job": FAST_VS_COMPARE,
    "lanes_beside_another_process": sorted(lane for lane, census in CENSUS.items() if census["foreign_pids"]),
    "comparison_label": FINDING["comparison_label"],
    "separates_from_reference": FINDING["separates_from_reference"],
    "rasterizing_mode_verified": bool(FINDING["separates_rasterizer_from_one_sample_path_tracer"]),
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent",
    "artifacts": len(RUN.artifacts),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE] probes={SUMMARY['modes_probed']} substituted={SUMMARY['probes_substituted']} lanes={SUMMARY['lanes_rendered']}/{SUMMARY['lanes_expected']} label={SUMMARY['comparison_label']} rasterizing_verified={SUMMARY['rasterizing_mode_verified']}")
print(f"[CLOSE artifacts] finding={FINDING_PATH} probe={PROBE_PATH} pairs={PAIRS_PATH} lanes={LANES_PATH} launch={LAUNCH_PATH} figures={FIGURE_PROBE},{FIGURE_PAIRS},{FIGURE_COMPUTE} summary={SUMMARY_PATH}")
print(f"[{EXPERIMENT} done] status=MEASURED green={bool(len(PROBE_TABLE))} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
