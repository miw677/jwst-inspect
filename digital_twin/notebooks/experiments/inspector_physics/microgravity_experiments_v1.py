# %% [markdown]
# # Microgravity Experiments V1
#
# Inspector physics study, experiment `microgravity_experiments_v1`, protocol `research/studies/inspector_physics/protocols/microgravity_experiments_v1.md`.
#
# The flight stages declare a zero-gravity physics scene because a freely falling observatory and everything drifting beside it share the same solar gravity. This experiment proves that convention holds inside PhysX with three measured gates from the physics guide's step 5: a force-free body keeps its velocity and its straight line, a floating-origin rebase is a coordinate move with no impulse, and a constant residual force reproduces the analytic acceleration of force over mass. All three phases run in one Kit session in the pinned Isaac Sim container.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. PhysX Session](#3-physx-session)
# - [4. Phase Evidence](#4-phase-evidence)
# - [5. Acceptance & Close-Out](#5-acceptance--close-out)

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

import dtlib
from dtlib import acceptance, allocation, config, container, figures, kitcontract, mlflow_run, perf, renderstage, report, run, telemetry

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "microgravity_experiments_v1"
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
MG_FLIGHT_STAGE = K("MG_FLIGHT_STAGE", "/data/shared/assets/digital_twin/flight_stages_v1/flight_stage_jwst_epoch.usda", config.as_path)
MG_STEPS = K("MG_STEPS", 600, int, test=K("MG_STEPS_TEST", 120, int))
MG_DT_S = K("MG_DT_S", 1.0 / 60.0, float, units="s", note="a whole multiple of the scene's declared stepping rate; the suite refuses a partial-substep size")
MG_BODY_MASS_KG = K("MG_BODY_MASS_KG", 12.0, float, units="kg")
MG_BODY_RADIUS_M = K("MG_BODY_RADIUS_M", 0.25, float, units="m")
MG_SPAWN_OFFSET_M = K("MG_SPAWN_OFFSET_M", 60.0, float, units="m")
MG_V0_MPS = K("MG_V0_MPS", 0.05, float, units="m/s")
MG_REBASE_OFFSET_M = K("MG_REBASE_OFFSET_M", 25.0, float, units="m")
MG_FORCE_N = K("MG_FORCE_N", 0.6, float, units="N")
MG_HOLD_TOL_MPS = K("MG_HOLD_TOL_MPS", 1e-6, float, units="m/s")
MG_LINE_TOL_M = K("MG_LINE_TOL_M", 1e-5, float, units="m")
MG_REBASE_TOL_MPS = K("MG_REBASE_TOL_MPS", 1e-6, float, units="m/s")
MG_ACCEL_TOL_FRACTION = K("MG_ACCEL_TOL_FRACTION", 1e-3, float, units="fraction")
MG_REQUIRED_MIB = K("MG_REQUIRED_MIB", 11602, int, units="MiB")
MG_TIMEOUT_S = K("MG_TIMEOUT_S", 3600.0, float, units="s")

EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
MG_EXPOSURE_TIME_S = K("MG_EXPOSURE_TIME_S", 0.02, float, units="s", note="contract completeness only; the physics session renders nothing")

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
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, physx=RUN.dir("physx"), mlflow=TRACKER.reason)

# %% [markdown]
# ## 3. PhysX Session
#
# ### 3.1 Run The Three-Phase Suite
#
# One container job step inside this allocation runs `programs.microgravity_suite`: author the probe over the flight stage, hold, rebase, and push, writing the gate report before the session closes. A missing budget blocks the suite with the measured deficit.

# %%
# run the microgravity suite as an in-allocation container step, budget gated
TEL.set_phase("physx_session")
stage = report.start("PHYSX SUITE", scene=MG_FLIGHT_STAGE.name, steps=MG_STEPS, dt_s=MG_DT_S, force_n=MG_FORCE_N)
SUITE_BLOCKER = ""
try:
    allocation.require(GRANTED, MG_REQUIRED_MIB, what="the PhysX microgravity session")
except allocation.AllocationError as exc:
    SUITE_BLOCKER = str(exc)
MG_REPORT = {}
if not SUITE_BLOCKER:
    contract = kitcontract.build(exposure=renderstage.exposure_from_knobs(K.values(), exposure_time_s=MG_EXPOSURE_TIME_S), denoiser=bool(RENDER_DENOISER), experience=str(KIT_EXPERIENCE))
    contract_path = RUN.dir("physx") / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    report_path = RUN.dir("physx") / "microgravity_report.json"
    argv = [
        container.PYTHON, "-m", "programs.microgravity_suite",
        "--scene", str(MG_FLIGHT_STAGE),
        "--contract", str(contract_path),
        "--out-dir", str(RUN.dir("physx")),
        "--report", str(report_path),
        "--steps", str(MG_STEPS),
        "--dt-s", str(MG_DT_S),
        "--body-mass-kg", str(MG_BODY_MASS_KG),
        "--body-radius-m", str(MG_BODY_RADIUS_M),
        "--spawn-offset-m", str(MG_SPAWN_OFFSET_M),
        "--initial-velocity-mps", str(MG_V0_MPS),
        "--rebase-offset-m", str(MG_REBASE_OFFSET_M),
        "--force-n", str(MG_FORCE_N),
        "--hold-tolerance-mps", str(MG_HOLD_TOL_MPS),
        "--line-tolerance-m", str(MG_LINE_TOL_M),
        "--rebase-tolerance-mps", str(MG_REBASE_TOL_MPS),
        "--accel-tolerance-fraction", str(MG_ACCEL_TOL_FRACTION),
    ]
    step_result = container.run_step(argv, log_path=RUN.dir("logs") / "microgravity_suite.log", timeout_s=MG_TIMEOUT_S, env={"DT_KIT_WARMUP_STEPS": str(int(KIT_WARMUP_STEPS))}, check=False, cache_name="microgravity_suite")
    if not report_path.exists():
        raise RuntimeError(f"the microgravity suite wrote no report; returncode={step_result.returncode} log={step_result.log_path}")
    MG_REPORT = json.loads(report_path.read_text(encoding="utf-8"))
    RUN.register(report_path, role="report")
    if MG_REPORT["status"] != "MEASURED":
        raise RuntimeError(f"microgravity suite failed: {MG_REPORT.get('failure', 'unknown')}")
    stage.done("MEASURED", suite_status=MG_REPORT["status"], gate_ok=MG_REPORT["gate"]["ok"], suite_elapsed_s=MG_REPORT["elapsed_s"])
else:
    print(f"microgravity suite BLOCKED: {SUITE_BLOCKER}")
    stage.done("BLOCKED", blocker=SUITE_BLOCKER[:160])

# %% [markdown]
# ## 4. Phase Evidence
#
# ### 4.1 Gates & Trajectories

# %%
# tabulate the gates and draw the per-phase trajectories
TEL.set_phase("phase_evidence")
stage = report.start("PHASE EVIDENCE", phases=3 if MG_REPORT else 0)
if MG_REPORT:
    # Line budgets come from the report itself: the knob floor plus the measured float32 spacing at the phase's
    # coordinate magnitude times its step count, which is the solver's representable precision, not a tuned number.
    GATE_TABLE = pd.DataFrame([
        {"phase": "free", "metric": "velocity_hold_error_mps", "value": MG_REPORT["free"]["gates"]["velocity_hold_error_mps"], "tolerance": MG_HOLD_TOL_MPS, "ok": MG_REPORT["free"]["gates"]["hold_ok"]},
        {"phase": "free", "metric": "line_error_m", "value": MG_REPORT["free"]["gates"]["line_error_m"], "tolerance": MG_REPORT["free"]["gates"]["line_budget_m"], "ok": MG_REPORT["free"]["gates"]["line_ok"]},
        {"phase": "rebase", "metric": "velocity_error_mps", "value": MG_REPORT["rebase"]["gates"]["velocity_error_mps"], "tolerance": MG_REBASE_TOL_MPS, "ok": MG_REPORT["rebase"]["gates"]["velocity_ok"]},
        {"phase": "rebase", "metric": "post_rebase_line_error_m", "value": MG_REPORT["rebase"]["gates"]["post_rebase_line_error_m"], "tolerance": MG_REPORT["rebase"]["gates"]["line_budget_m"], "ok": MG_REPORT["rebase"]["gates"]["line_ok"]},
        {"phase": "residual", "metric": "acceleration_error_fraction", "value": MG_REPORT["residual"]["gates"]["acceleration_error_fraction"], "tolerance": MG_ACCEL_TOL_FRACTION, "ok": MG_REPORT["residual"]["gates"]["acceleration_ok"]},
        {"phase": "residual", "metric": "parabola_error_m", "value": MG_REPORT["residual"]["gates"]["parabola_error_m"], "tolerance": MG_REPORT["residual"]["gates"]["parabola_budget_m"], "ok": MG_REPORT["residual"]["gates"]["parabola_ok"]},
    ])
    display(GATE_TABLE)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, phase in zip(axes, ("free", "rebase", "residual"), strict=True):
        trace = MG_REPORT[phase]["trace"]
        t = [row["t_s"] for row in trace]
        for axis_index, label in enumerate("xyz"):
            ax.plot(t, [row["velocity"][axis_index] for row in trace], label=f"v{label}")
        ax.set_xlabel("phase time (s)")
        ax.set_ylabel("velocity (m/s)")
        ax.set_title(f"{phase}: {MG_REPORT[phase]['steps']} steps")
        ax.legend(fontsize=7)
    fig.suptitle(f"PhysX microgravity phases, gate ok {MG_REPORT['gate']['ok']}")
    figures.publish(
        fig,
        RUN.dir("figures") / "microgravity_phases.png",
        subject="velocity components across the free, rebase, and residual phases of the PhysX microgravity suite",
        sidecar={"run_id": RUN.run_id, "gates": MG_REPORT["gate"], "free": MG_REPORT["free"]["gates"], "rebase": MG_REPORT["rebase"]["gates"], "residual": MG_REPORT["residual"]["gates"]},
        dpi=FIGURE_DPI,
    )
    stage.done("MEASURED", gate_ok=MG_REPORT["gate"]["ok"])
else:
    GATE_TABLE = pd.DataFrame()
    stage.done("SKIPPED", reason=SUITE_BLOCKER or "no report")

# %% [markdown]
# ## 5. Acceptance & Close-Out
#
# ### 5.1 Acceptance Criteria

# %%
# score every criterion of this stage against a measurement made above
TEL.set_phase("acceptance_and_close_out")
stage = report.start("ACCEPTANCE", experiment=EXPERIMENT, criteria=4)
ACCEPT.record(
    "MG-01",
    "A force-free body holds its velocity and straight line in the zero-gravity flight scene",
    passed=(MG_REPORT["free"]["gates"]["hold_ok"] and MG_REPORT["free"]["gates"]["line_ok"]) if MG_REPORT else None,
    measured=(f"hold_error={MG_REPORT['free']['gates']['velocity_hold_error_mps']:.2e}mps line_error={MG_REPORT['free']['gates']['line_error_m']:.2e}m" if MG_REPORT else f"unmeasured: {SUITE_BLOCKER}"),
    evidence=str(RUN.dir("physx") / "microgravity_report.json"),
)
ACCEPT.record(
    "MG-02",
    "A floating-origin rebase moves coordinates without an impulse",
    passed=(MG_REPORT["rebase"]["gates"]["velocity_ok"] and MG_REPORT["rebase"]["gates"]["line_ok"]) if MG_REPORT else None,
    measured=(f"velocity_error={MG_REPORT['rebase']['gates']['velocity_error_mps']:.2e}mps line_error={MG_REPORT['rebase']['gates']['post_rebase_line_error_m']:.2e}m" if MG_REPORT else f"unmeasured: {SUITE_BLOCKER}"),
    evidence=str(RUN.dir("physx") / "microgravity_report.json"),
)
ACCEPT.record(
    "MG-03",
    "A constant residual force reproduces the analytic acceleration and its symplectic-Euler parabola",
    passed=(MG_REPORT["residual"]["gates"]["acceleration_ok"] and MG_REPORT["residual"]["gates"]["parabola_ok"]) if MG_REPORT else None,
    measured=(f"accel_error={MG_REPORT['residual']['gates']['acceleration_error_fraction']:.2e} parabola_error={MG_REPORT['residual']['gates']['parabola_error_m']:.2e}m" if MG_REPORT else f"unmeasured: {SUITE_BLOCKER}"),
    evidence=str(RUN.dir("figures") / "microgravity_phases.png"),
)
ACCEPT.record(
    "MG-04",
    "The suite reports MEASURED with its session stage and scene identity recorded",
    passed=(MG_REPORT.get("status") == "MEASURED" and bool(MG_REPORT.get("session_stage"))) if MG_REPORT else None,
    measured=(f"status={MG_REPORT.get('status')} scene_sha={MG_REPORT.get('scene_sha256', '')[:16]}" if MG_REPORT else f"unmeasured: {SUITE_BLOCKER}"),
    evidence=str(RUN.dir("physx")),
)
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
stage.done("MEASURED" if ACCEPT.green else "FAILED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 5.2 Run Manifest, Compute & Summary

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
    "gate": MG_REPORT.get("gate", {}),
    "blocker": SUITE_BLOCKER or "none",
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
# ### 5.3 Feeds Into
#
# `force_attitude_dynamics_v1` builds on these gates: once free fall, rebase, and constant force behave, the attitude experiment can trust PhysX with the calibrated inertia tensor and explicit torques, per the physics guide's step 6 and section 11.
