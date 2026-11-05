# %% [markdown]
# # Deployment Mechanisms V1
#
# Inspector physics study, experiment `deployment_mechanisms_v1`, protocol `research/studies/inspector_physics/protocols/deployment_mechanisms_v1.md`.
#
# The stretch mechanics tier of the physics guide's section 13: a velocity-driven hinge deploys a panel on a free-floating base inside PhysX, where the base must counter-rotate and the pair's total angular momentum must stay bounded by the constraint-solver budget; a statically imbalanced wheel must force at its spin frequency with rate-squared amplitude; and seeded micrometeoroid impulses must arrive at their Poisson expectation and accumulate as a rate random walk. Only the articulation needs a GPU; the disturbance studies are host-side generators with analytic gates.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Free-Base Articulation](#3-free-base-articulation)
# - [4. Wheel Imbalance Spectrum](#4-wheel-imbalance-spectrum)
# - [5. Micrometeoroid Random Walk](#5-micrometeoroid-random-walk)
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
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import signal

import dtlib
from dtlib import acceptance, allocation, config, container, disturbance, figures, kitcontract, mlflow_run, perf, renderstage, report, run, telemetry

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "deployment_mechanisms_v1"
STUDY = "inspector_physics"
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
DM_FLIGHT_STAGE = K("DM_FLIGHT_STAGE", "/data/shared/assets/digital_twin/flight_stages_v1/flight_stage_jwst_epoch.usda", config.as_path)
DM_STEPS = K("DM_STEPS", 480, int, test=K("DM_STEPS_TEST", 120, int))
DM_DT_S = K("DM_DT_S", 1.0 / 60.0, float, units="s")
DM_BASE_MASS_KG = K("DM_BASE_MASS_KG", 400.0, float, units="kg")
DM_PANEL_MASS_KG = K("DM_PANEL_MASS_KG", 40.0, float, units="kg")
DM_PANEL_LENGTH_M = K("DM_PANEL_LENGTH_M", 3.0, float, units="m")
DM_DRIVE_VELOCITY_DEG_S = K("DM_DRIVE_VELOCITY_DEG_S", 10.0, float, units="deg/s")
DM_DRIVE_DAMPING = K("DM_DRIVE_DAMPING", 100.0, float, note="a stable drive stiffness at the scene stepping rate; the measured instability at 1.0e4 is recorded in the config note")
DM_MOMENTUM_TOL_FRACTION = K("DM_MOMENTUM_TOL_FRACTION", 0.05, float, units="fraction")
DM_REQUIRED_MIB = K("DM_REQUIRED_MIB", 11602, int, units="MiB")
DM_TIMEOUT_S = K("DM_TIMEOUT_S", 3600.0, float, units="s")

DM_WHEEL_IMBALANCE_KG_M = K("DM_WHEEL_IMBALANCE_KG_M", 1e-5, float, units="kg m", note="study value, labeled")
DM_WHEEL_RATES_HZ = np.array([float(v) for v in K("DM_WHEEL_RATES_HZ", "10,20,40", config.as_str_list)])
DM_WHEEL_DURATION_S = K("DM_WHEEL_DURATION_S", 20.0, float, units="s")
DM_WHEEL_SAMPLES_HZ = K("DM_WHEEL_SAMPLES_HZ", 2000.0, float, units="Hz")
DM_TONE_TOL_HZ = K("DM_TONE_TOL_HZ", 0.5, float, units="Hz")
DM_EXPONENT_TOL = K("DM_EXPONENT_TOL", 0.05, float)

DM_MM_RATE_PER_S = K("DM_MM_RATE_PER_S", 0.02, float, units="1/s", note="illustrative rate, labeled; not a flux claim")
DM_MM_DURATION_S = K("DM_MM_DURATION_S", 40000.0, float, units="s")
DM_MM_MASS_KG = K("DM_MM_MASS_KG", 1e-9, float, units="kg", note="illustrative impactor mass, labeled")
DM_MM_SPEED_M_S = K("DM_MM_SPEED_M_S", 2e4, float, units="m/s")
DM_MM_LEVER_M = K("DM_MM_LEVER_M", 3.0, float, units="m")
DM_MM_SAMPLES = K("DM_MM_SAMPLES", 4001, int)
DM_MM_COUNT_SIGMA = K("DM_MM_COUNT_SIGMA", 5.0, float)

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
DM_EXPOSURE_TIME_S = K("DM_EXPOSURE_TIME_S", 0.02, float, units="s", note="contract completeness only; the physics session renders nothing")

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
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("physx",), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
TRACKER = mlflow_run.Tracker.open(EXPERIMENT, tags={"stage": EXPERIMENT, "run_id": RUN.run_id, "run_mode": K.run_mode, "target": TARGET})
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. Free-Base Articulation
#
# ### 3.1 Deploy The Panel
#
# One container job step runs `programs.deployment_suite`: a free base box with a velocity-driven revolute hinge deploying a panel, momentum tracked about the pair's centre of mass. A missing budget blocks with the measured deficit.

# %%
# run the deployment suite as an in-allocation container step, budget gated
TEL.set_phase("articulation")
stage = report.start("DEPLOYMENT SUITE", scene=DM_FLIGHT_STAGE.name, steps=DM_STEPS, drive_deg_s=DM_DRIVE_VELOCITY_DEG_S)
DM_BLOCKER = ""
try:
    allocation.require(GRANTED, DM_REQUIRED_MIB, what="the PhysX articulation session")
except allocation.AllocationError as exc:
    DM_BLOCKER = str(exc)
DM_REPORT = {}
if not DM_BLOCKER:
    contract = kitcontract.build(exposure=renderstage.exposure_from_knobs(K.values(), exposure_time_s=DM_EXPOSURE_TIME_S), denoiser=bool(RENDER_DENOISER), experience=str(KIT_EXPERIENCE))
    contract_path = RUN.dir("physx") / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    report_path = RUN.dir("physx") / "deployment_report.json"
    argv = [
        container.PYTHON, "-m", "programs.deployment_suite",
        "--scene", str(DM_FLIGHT_STAGE),
        "--contract", str(contract_path),
        "--out-dir", str(RUN.dir("physx")),
        "--report", str(report_path),
        "--steps", str(DM_STEPS),
        "--dt-s", str(DM_DT_S),
        "--base-mass-kg", str(DM_BASE_MASS_KG),
        "--panel-mass-kg", str(DM_PANEL_MASS_KG),
        "--panel-length-m", str(DM_PANEL_LENGTH_M),
        "--drive-velocity-deg-s", str(DM_DRIVE_VELOCITY_DEG_S),
        "--drive-damping", str(DM_DRIVE_DAMPING),
        "--momentum-tolerance-fraction", str(DM_MOMENTUM_TOL_FRACTION),
    ]
    step_result = container.run_step(argv, log_path=RUN.dir("logs") / "deployment_suite.log", timeout_s=DM_TIMEOUT_S, env={"DT_KIT_WARMUP_STEPS": str(int(KIT_WARMUP_STEPS))}, check=False, cache_name="deployment_suite")
    if not report_path.exists():
        raise RuntimeError(f"the deployment suite wrote no report; returncode={step_result.returncode} log={step_result.log_path}")
    DM_REPORT = json.loads(report_path.read_text(encoding="utf-8"))
    RUN.register(report_path, role="report")
    if DM_REPORT["status"] != "MEASURED":
        raise RuntimeError(f"deployment suite failed: {DM_REPORT.get('failure', 'unknown')}")
    display(pd.DataFrame([DM_REPORT["gate"]]))
    stage.done("MEASURED", gate_ok=DM_REPORT["gate"]["ok"], drift_fraction=round(DM_REPORT["deployment"]["drift_fraction"], 4))
else:
    print(f"deployment suite BLOCKED: {DM_BLOCKER}")
    stage.done("BLOCKED", blocker=DM_BLOCKER[:160])

# %% [markdown]
# ### 3.2 Articulation Figure

# %%
# plot the hinge rates and the momentum drift across the deployment
stage = report.start("ARTICULATION FIGURE", rows=len(DM_REPORT.get("deployment", {}).get("trace", [])))
if DM_REPORT:
    trace = pd.DataFrame(DM_REPORT["deployment"]["trace"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(trace["t_s"], trace["panel_omega_z_rad_s"], label="panel")
    axes[0].plot(trace["t_s"], trace["base_omega_z_rad_s"], label="base")
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel("angular rate about the hinge axis (rad/s)")
    axes[0].set_title("Momentum exchange: the base counter-rotates")
    axes[0].legend(fontsize=8)
    axes[1].plot(trace["t_s"], trace["drift_nms"])
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("total momentum drift (N m s)")
    axes[1].set_title(f"Drift against the {DM_REPORT['deployment']['momentum_scale_nms']:.2f} N m s panel scale")
    figures.publish(
        fig,
        RUN.dir("figures") / "deployment.png",
        subject="hinge-axis angular rates of the deploying panel and its counter-rotating free base, with the total momentum drift beside them",
        sidecar={"run_id": RUN.run_id, "gate": DM_REPORT["gate"], "drift_fraction": DM_REPORT["deployment"]["drift_fraction"], "momentum_scale_nms": DM_REPORT["deployment"]["momentum_scale_nms"]},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", drift_fraction=round(DM_REPORT["deployment"]["drift_fraction"], 4))
else:
    stage.done("SKIPPED", reason=DM_BLOCKER or "no report")

# %% [markdown]
# ## 4. Wheel Imbalance Spectrum
#
# ### 4.1 Tone & Scaling
#
# The imbalance generator runs at each knob spin rate; the Welch spectrum must peak at the spin frequency and the root-mean-square amplitude must scale as the rate squared.

# %%
# generate the forcing at each rate and gate the tone and the exponent
TEL.set_phase("wheel_imbalance")
stage = report.start("WHEEL IMBALANCE", rates_hz=DM_WHEEL_RATES_HZ.tolist(), imbalance_kg_m=DM_WHEEL_IMBALANCE_KG_M)
times = np.arange(0.0, DM_WHEEL_DURATION_S, 1.0 / DM_WHEEL_SAMPLES_HZ)
SPECTRA, rms_values, tone_errors = {}, [], []
for rate in DM_WHEEL_RATES_HZ:
    force = disturbance.wheel_imbalance_force(times, np.full_like(times, rate), DM_WHEEL_IMBALANCE_KG_M)
    frequencies, power = signal.welch(force[:, 0], fs=DM_WHEEL_SAMPLES_HZ, nperseg=4096)
    SPECTRA[float(rate)] = (frequencies, power)
    peak_hz = float(frequencies[int(np.argmax(power[1:])) + 1])
    rms = float(np.sqrt((force**2).sum(axis=1).mean()))
    rms_values.append(rms)
    tone_errors.append(abs(peak_hz - rate))
    stage.step(rate_hz=float(rate), peak_hz=peak_hz, rms_n=f"{rms:.3e}")
EXPONENT = disturbance.amplitude_scaling_exponent(DM_WHEEL_RATES_HZ, np.array(rms_values))
TONE_OK = max(tone_errors) <= DM_TONE_TOL_HZ
EXPONENT_OK = abs(EXPONENT - 2.0) <= DM_EXPONENT_TOL
stage.done("MEASURED" if TONE_OK and EXPONENT_OK else "FAILED", exponent=round(EXPONENT, 4), worst_tone_error_hz=round(max(tone_errors), 3))

# %% [markdown]
# ### 4.2 Spectrum Figure

# %%
# plot the spectra and the amplitude scaling
stage = report.start("SPECTRUM FIGURE", rates=len(SPECTRA))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for rate, (frequencies, power) in SPECTRA.items():
    axes[0].semilogy(frequencies, power, label=f"{rate:.0f} Hz")
axes[0].set_xlim(0, DM_WHEEL_RATES_HZ.max() * 2)
axes[0].set_xlabel("frequency (Hz)")
axes[0].set_ylabel("power spectral density (N$^2$/Hz)")
axes[0].set_title("Imbalance tone at the spin frequency")
axes[0].legend(fontsize=8)
axes[1].loglog(DM_WHEEL_RATES_HZ, rms_values, marker="o")
axes[1].set_xlabel("spin rate (Hz)")
axes[1].set_ylabel("forcing RMS (N)")
axes[1].set_title(f"Amplitude exponent {EXPONENT:.3f}, expectation 2")
figures.publish(
    fig,
    RUN.dir("figures") / "wheel_imbalance.png",
    subject="Welch spectra of the imbalance forcing at each spin rate and the log-log amplitude scaling against the rate-squared expectation",
    sidecar={"run_id": RUN.run_id, "rates_hz": DM_WHEEL_RATES_HZ.tolist(), "rms_n": rms_values, "exponent": EXPONENT, "tone_errors_hz": tone_errors},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", exponent=round(EXPONENT, 4))

# %% [markdown]
# ## 5. Micrometeoroid Random Walk
#
# ### 5.1 Seeded Arrivals & Rate History
#
# Seeded Poisson arrivals kick the calibrated inertia through isotropic torque impulses; the event count must sit at its expectation and the rate history must step exactly at arrivals.

# %%
# generate the impulse train and gate the count and the accumulated rate
TEL.set_phase("micrometeoroids")
stage = report.start("MICROMETEOROIDS", rate_per_s=DM_MM_RATE_PER_S, duration_s=DM_MM_DURATION_S, mass_kg=DM_MM_MASS_KG)
CALIBRATION = json.loads((TEAM_ROOT / "data" / "calibration" / "mission_frames_jwst.json").read_text(encoding="utf-8"))
INERTIA = np.array(CALIBRATION["inertia_kg_m2"])
EVENTS = disturbance.micrometeoroid_events(rate_per_s=DM_MM_RATE_PER_S, duration_s=DM_MM_DURATION_S, mass_kg=DM_MM_MASS_KG, speed_m_s=DM_MM_SPEED_M_S, lever_m=DM_MM_LEVER_M, seed=run.PROJECT_SEED)
OMEGA = disturbance.rate_random_walk(EVENTS, inertia_kg_m2=INERTIA, duration_s=DM_MM_DURATION_S, samples=DM_MM_SAMPLES)
expectation = DM_MM_RATE_PER_S * DM_MM_DURATION_S
COUNT_OK = abs(EVENTS["count"] - expectation) <= DM_MM_COUNT_SIGMA * np.sqrt(expectation)
grid = np.linspace(0.0, DM_MM_DURATION_S, DM_MM_SAMPLES)
# The exact invariant: the final rate equals the inertia inverse applied to the summed torque impulses; a grid bin
# can hold several arrivals, so counting visible steps would only measure the sampling, not the physics.
expected_final = np.linalg.solve(INERTIA, EVENTS["torque_impulses_nms"].sum(axis=0)) if EVENTS["count"] else np.zeros(3)
SUM_OK = bool(np.allclose(OMEGA[-1], expected_final, rtol=1e-12, atol=1e-18))
print(f"events {EVENTS['count']} against expectation {expectation:.0f}, final |omega| {np.linalg.norm(OMEGA[-1]):.3e} rad/s, impulse-sum exact {SUM_OK}")
stage.done("MEASURED" if COUNT_OK and SUM_OK else "FAILED", events=EVENTS["count"], expectation=round(expectation, 1), impulse_sum_exact=SUM_OK)

# %% [markdown]
# ### 5.2 Random-Walk Figure

# %%
# plot the accumulated body rate across the impulse train
stage = report.start("RANDOM WALK FIGURE", events=EVENTS["count"])
fig, ax = plt.subplots(figsize=(9, 4.2))
for axis_index, label in enumerate("xyz"):
    ax.plot(grid / 3600.0, OMEGA[:, axis_index] * 1e9, label=f"omega {label}")
ax.set_xlabel("time (hour)")
ax.set_ylabel("body rate (nrad/s)")
ax.set_title(f"Rate random walk from {EVENTS['count']} seeded impulses over {DM_MM_DURATION_S / 3600:.1f} hours")
ax.legend(fontsize=8)
figures.publish(
    fig,
    RUN.dir("figures") / "micrometeoroid_walk.png",
    subject="the body-rate random walk accumulated from seeded Poisson micrometeoroid torque impulses through the calibrated inertia",
    sidecar={"run_id": RUN.run_id, "events": EVENTS["count"], "expectation": expectation, "final_omega_rad_s": OMEGA[-1].tolist(), "rate_per_s": DM_MM_RATE_PER_S, "labeled": "illustrative rate and mass, not a flux claim"},
    dpi=FIGURE_DPI,
)
stage.done("MEASURED", events=EVENTS["count"])

# %% [markdown]
# ## 6. Acceptance & Close-Out
#
# ### 6.1 Acceptance Criteria

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=4)
ACCEPT.record(
    "DM-01",
    "The hinged panel deploys on the free base with counter-rotation and bounded total momentum",
    passed=(DM_REPORT["gate"]["ok"] if DM_REPORT else None),
    measured=(f"drift_fraction={DM_REPORT['deployment']['drift_fraction']:.4f} budget={DM_MOMENTUM_TOL_FRACTION} base_wz={DM_REPORT['deployment']['final_base_omega_z_rad_s']:.5f} panel_wz={DM_REPORT['deployment']['final_panel_omega_z_rad_s']:.5f}" if DM_REPORT else f"unmeasured: {DM_BLOCKER}"),
    evidence=str(RUN.dir("physx") / "deployment_report.json"),
)
ACCEPT.record(
    "DM-02",
    "Wheel imbalance forces at the spin frequency with rate-squared amplitude",
    passed=TONE_OK and EXPONENT_OK,
    measured=f"worst_tone_error={max(tone_errors):.3f}Hz tol={DM_TONE_TOL_HZ}Hz exponent={EXPONENT:.4f} tol=2±{DM_EXPONENT_TOL}",
    evidence=str(RUN.dir("figures") / "wheel_imbalance.png"),
)
ACCEPT.record(
    "DM-03",
    "Micrometeoroid impulses arrive at their Poisson expectation and accumulate exactly through the inertia",
    passed=COUNT_OK and SUM_OK,
    measured=f"events={EVENTS['count']} expectation={expectation:.0f} sigma_budget={DM_MM_COUNT_SIGMA} impulse_sum_exact={SUM_OK}",
    evidence=str(RUN.dir("figures") / "micrometeoroid_walk.png"),
)
ACCEPT.record(
    "DM-04",
    "The articulation session reports MEASURED with its stage identity recorded",
    passed=(DM_REPORT.get("status") == "MEASURED" and bool(DM_REPORT.get("session_stage"))) if DM_REPORT else None,
    measured=(f"status={DM_REPORT.get('status')} scene_sha={DM_REPORT.get('scene_sha256', '')[:16]}" if DM_REPORT else f"unmeasured: {DM_BLOCKER}"),
    evidence=str(RUN.dir("physx")),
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
    "deployment_gate": DM_REPORT.get("gate", {}),
    "imbalance_exponent": EXPONENT,
    "micrometeoroid_events": EVENTS["count"],
    "blocker": DM_BLOCKER or "none",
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
# The articulation gate extends the free-fall and attitude certifications to jointed mechanisms; the disturbance spectra and impulse walks are inputs the pointing-stability narrative of the physics guide's section 13 can cite when a sensor-noise stage consumes them.
