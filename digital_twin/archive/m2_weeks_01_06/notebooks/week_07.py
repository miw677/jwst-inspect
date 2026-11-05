# %% [markdown]
# # Week 7: Scene V2 Assembly & Regression Design
#
# Digital Twin, Phase 3, week 7, opening Monday September 7. Weeks 1 to 6 are closed and locked, so this week extends the phase rather than editing it.
#
# Three things start here. The v2 assembly integrates the rebuilt target, the bound material library and the lighting presets into one layered stage while keeping the interface layout byte-compatible with v1.1, so a consumer's swap-in stays drop-in. The render regression suite is designed against the v1.1 render set as its golden baseline, with every threshold a documented knob. The v1.1 backlog is triaged into owners and windows, taking its input from the weeks 1 to 6 audit and the outstanding cross-group sign-offs.
#
# This file is the landing place for that work. It resolves its parameters, asserts what it inherited from the locked release, and reports what it found. Stages are added below as the week proceeds; nothing here reaches into a frozen week.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Parameters](#1-setup--parameters)
# - [2. Inherited Release](#2-inherited-release)
# - [3. Open Items Carried Forward](#3-open-items-carried-forward)
# - [4. Acceptance & Close-Out](#4-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Parameters
#
# ### 1.1 Imports & Run Identity

# %%
# imports
import json
import time
from pathlib import Path

import pandas as pd
from IPython.display import display

from dtlib import acceptance, allocation, config, mlflow_run, report, run

NOTEBOOK_STARTED = time.perf_counter()
WEEK = "week_07"
TEAM_ROOT = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.cwd().parent
report.defined("IMPORTS", week=WEEK, team_root=str(TEAM_ROOT), pandas=pd.__version__)

# %% [markdown]
# ### 1.2 Parameters
#
# Every tunable resolves once, here, from `config/week_07.yaml` with a `DT_` environment override, and the registry freezes so no later cell can introduce one.

# %%
# resolve every parameter, then freeze the registry
K = config.Registry(WEEK, TEAM_ROOT / "config" / f"{WEEK}.yaml")
RUNS_ROOT = K("RUNS_ROOT", TEAM_ROOT / "runs", config.as_path)
MLFLOW_TASK_ID = K("MLFLOW_TASK_ID", "G1-09")
INTERFACE_DIR = K("INTERFACE_DIR", TEAM_ROOT / "interface", config.as_path, test=K("INTERFACE_DIR_TEST", TEAM_ROOT / "interface_test", config.as_path), note="test mode reads and publishes its own tree so a pre-check can never overwrite the live interface")
ASSETS_ROOT = K("ASSETS_ROOT", "/data/shared/assets", config.as_path)
INHERITED_RELEASE = K("INHERITED_RELEASE", "jwst_inspect_scene_v1_1", note="the locked weeks 1 to 6 release this week builds v2 from")
AUDIT_REPORT = K("AUDIT_REPORT", TEAM_ROOT / "docs" / "weeks1_6_audit_report.md", config.as_path)
SIGNOFF_RECORD = K("SIGNOFF_RECORD", "cross_group_signoff_v1.json", note="the cross-group reviews weeks 1 to 6 left open")
CONFIG_HASH = K.freeze()

FLOOR_CHECKS = pd.DataFrame(acceptance.enforce_floors(K.values(), acceptance.load_floors(), run_mode=K.run_mode))
RUN = run.Run.open(WEEK, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("reports", "figures", "interface"), resolved_config_yaml=K.to_yaml())
ALLOC = allocation.detect()
TRACKER = mlflow_run.Tracker.open(MLFLOW_TASK_ID, tags={"week": WEEK, "run_id": RUN.run_id})
ACCEPT = acceptance.Sheet(WEEK)
display(pd.DataFrame(K.rows())[["knob", "value", "source", "units"]])
report.defined("PARAMETERS", run_id=RUN.run_id, config_hash=CONFIG_HASH[:16], knobs=len(K.rows()), floors_checked=len(FLOOR_CHECKS), job=ALLOC.job_id or "absent", shards=ALLOC.shards, tracking=TRACKER.reason)

# %% [markdown]
# ## 2. Inherited Release
#
# ### 2.1 What V1.1 Published
#
# The v2 assembly must keep the interface layout identical to v1.1 so a downstream swap-in stays drop-in. That starts by reading what v1.1 actually shipped, from the locked release rather than from a document.

# %%
# read the locked release the v2 assembly inherits, and assert it is the one the gate certified
stage = report.start("INHERITED", release=INHERITED_RELEASE, assets_root=str(ASSETS_ROOT))
RELEASE_DIR = ASSETS_ROOT / INHERITED_RELEASE
GATE_REPORT = RELEASE_DIR / "acceptance_report.json"
if not GATE_REPORT.exists():
    raise FileNotFoundError(f"the inherited release carries no acceptance report at {GATE_REPORT}; v2 cannot start from an uncertified base")

GATE = json.loads(GATE_REPORT.read_text(encoding="utf-8"))
PUBLISHED_BY = GATE["stage"].split("/runs/")[-1].split("/")[0]
RELEASE_FILES = sorted(path for path in RELEASE_DIR.rglob("*") if path.is_file())
stage.step(published_by_run=PUBLISHED_BY, gate_green=GATE.get("green"), dimensions=f"{GATE.get('dimensions_passing')}/{GATE.get('dimensions_total')}", files=len(RELEASE_FILES))

INTERFACE_LAYOUT = pd.DataFrame(
    [{"name": path.relative_to(RELEASE_DIR).as_posix(), "bytes": path.stat().st_size, "suffix": path.suffix or "dir"} for path in RELEASE_FILES if path.parent == RELEASE_DIR]
).sort_values("name")
display(INTERFACE_LAYOUT)
stage.done("VALIDATED", published_by_run=PUBLISHED_BY, gate_green=GATE.get("green"), top_level_entries=len(INTERFACE_LAYOUT), total_files=len(RELEASE_FILES))

# %% [markdown]
# ## 3. Open Items Carried Forward
#
# ### 3.1 What Weeks 1 To 6 Left Open
#
# The audit that closed weeks 1 to 6 recorded what no run could close. Those items are this week's triage input, so the week reads them rather than restating them.

# %%
# read the outstanding cross-group reviews the closed phase left open
stage = report.start("CARRIED", signoff_record=SIGNOFF_RECORD, audit=str(AUDIT_REPORT))
SIGNOFF_PATH = INTERFACE_DIR / SIGNOFF_RECORD
if not SIGNOFF_PATH.exists():
    stage.note("no sign-off record found, so nothing is carried forward from it", path=str(SIGNOFF_PATH))
    OPEN_REVIEWS = pd.DataFrame(columns=["id", "subject", "reviewer_required", "status"])
else:
    RECORD = json.loads(SIGNOFF_PATH.read_text(encoding="utf-8"))
    OPEN_REVIEWS = pd.DataFrame([{"id": r["id"], "subject": r["subject"], "reviewer_required": r["reviewer_required"], "status": r["status"]} for r in RECORD["requests"]])
    stage.step(requests=len(OPEN_REVIEWS), awaiting=int((OPEN_REVIEWS["status"] == "awaiting_reviewer").sum()))

display(OPEN_REVIEWS)
AUDIT_PRESENT = AUDIT_REPORT.exists()
stage.done("MEASURED", open_reviews=len(OPEN_REVIEWS), awaiting=int((OPEN_REVIEWS["status"] == "awaiting_reviewer").sum()) if len(OPEN_REVIEWS) else 0, audit_report_present=AUDIT_PRESENT)

# %% [markdown]
# ## 4. Acceptance & Close-Out
#
# ### 4.1 Week Verdict
#
# The week scores its own criteria from the values the cells above measured, and closes by naming its run, its artifacts and its elapsed time.

# %%
# score this week against the values the cells above measured
stage = report.start("ACCEPTANCE", week=WEEK, run_id=RUN.run_id)
GATE_COMPLETE = bool(GATE.get("green")) and GATE.get("dimensions_passing") == GATE.get("dimensions_total")
ACCEPT.record(
    "W7-01",
    "The v2 assembly starts from a release whose gate was green on every dimension",
    passed=GATE_COMPLETE,
    measured=report.fields(published_by_run=PUBLISHED_BY, gate_green=GATE.get("green"), dimensions=f"{GATE.get('dimensions_passing')}/{GATE.get('dimensions_total')}", files=len(RELEASE_FILES)),
    evidence=str(GATE_REPORT),
)
ACCEPT.record(
    "W7-02",
    "The items weeks 1 to 6 left open are read from their own record rather than restated",
    passed=(True if AUDIT_PRESENT and len(OPEN_REVIEWS) else None),
    measured=report.fields(open_reviews=len(OPEN_REVIEWS), audit_report_present=AUDIT_PRESENT),
    evidence=str(SIGNOFF_PATH),
)
display(ACCEPT.frame)
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload, role="report")
stage.done("MEASURED" if ACCEPT.green else "BLOCKED", criteria=sum(ACCEPT.counts.values()), green=ACCEPT.green, counts=report.fields(**ACCEPT.counts), path=ACCEPTANCE_PATH.name)

# %% [markdown]
# ### 4.2 Close-Out
#
# Close the run with its identity, its verdict and the measured wall clock, so a restart point is obvious from the run directory alone.

# %%
# close the run with its identity, its verdict and the elapsed wall clock
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(), "run_mode": K.run_mode, "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts,
    "inherited_release": INHERITED_RELEASE, "inherited_published_by_run": PUBLISHED_BY, "inherited_gate_green": GATE.get("green"), "inherited_files": len(RELEASE_FILES),
    "open_reviews": len(OPEN_REVIEWS), "audit_report_present": AUDIT_PRESENT,
    "mlflow": TRACKER.state(), "artifacts": len(RUN.artifacts), "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
TRACKER.params({"run_id": RUN.run_id, "config_hash": CONFIG_HASH, "run_mode": K.run_mode})
TRACKER.metrics({"acceptance_pass": float(ACCEPT.counts["PASS"]), "acceptance_blocked": float(ACCEPT.counts["BLOCKED"]), "elapsed_s": float(ELAPSED_S)})
TRACKER.artifact(SUMMARY_PATH)
TRACKER.close("FINISHED" if ACCEPT.green else "FAILED")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{WEEK} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)
