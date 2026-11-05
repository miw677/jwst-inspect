# %% [markdown]
# # Native Observatory Handoff Verification
#
# Reuse and reproduction study, experiment `native_observatory_v1`, protocol `research/studies/reuse_reproduction/protocols/native_observatory_v1.md`.
#
# Verify the Solar System Observatory and VERITAS H handoff from its selected scene, dependency closure, maneuver preflight, live connector receipt, presentation readback, Console audit, component suites, surveys and publication manifest. Recompute file hashes and actual survey pixel counts, then report acceptance against the retained requirement ledger. Scientific claims remain limited to the evidence attached to each requirement.
#
# Every number displayed below is read from a retained artifact whose path is printed beside it.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Source Identity](#3-source-identity)
# - [4. Scene & Configuration Fixity](#4-scene--configuration-fixity)
# - [5. Retained Receipts](#5-retained-receipts)
# - [6. Requirement Ledger](#6-requirement-ledger)
# - [7. Mission Ledger & Survey Coverage](#7-mission-ledger--survey-coverage)
# - [8. Publication Manifest & Log Receipts](#8-publication-manifest--log-receipts)
# - [9. Acceptance & Close-Out](#9-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment

# %%
# imports
import csv  # agent log index rows
import hashlib  # sha256 of retained artifacts
import json  # receipts
import os  # environment knobs and attempt binding
import platform  # environment record
import sys  # interpreter identity
import time  # wall clock of the whole notebook
from pathlib import Path  # every path

import cupy as cp  # allocated CUDA buffer reductions
import matplotlib.pyplot as plt  # figures
import numpy as np  # seeded arithmetic
import pandas as pd  # tables
from IPython.display import display  # dataframe display

import dtlib  # package identity
from dtlib import acceptance, allocation, config, figures, perf, report, run, telemetry  # harness
from observatory.coverage import verify_sequence_coverage  # actual buffer and retained coverage agreement
from observatory.layout import SUBTREES, package_root, subtree_roots  # owned subtrees
from observatory.publication import checked_suites, checked_sweep, contained_file, suite_test_identity, verify_publication  # release gates
from observatory.readiness import source_identity  # subtree digests

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "native_observatory_v1"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, package_root=package_root())

# %% [markdown]
# ### 1.2 Allocation
#
# Run verification inside a GPU grant. Recompute scientific semantic pixel counts on the granted device and compare them with the retained coverage tables; file custody checks and document export share the allocation.

# %%
# read the allocation this notebook runs in
GRANTED = allocation.detect()
if not GRANTED.in_allocation or GRANTED.shards < 1 or len(GRANTED.device_uuids) != 1:
    raise RuntimeError(f"verification requires one scheduled GPU: job={GRANTED.job_id} shards={GRANTED.shards} devices={GRANTED.device_uuids}")
if os.environ.get("CUDA_VISIBLE_DEVICES") != os.environ.get("DT_VERIFY_GPU_UUID") or not os.environ.get("DT_VERIFY_GPU_UUID", "").startswith("GPU-"):
    raise RuntimeError("verification requires CUDA_VISIBLE_DEVICES pinned to the allocated DT_VERIFY_GPU_UUID")
if cp.cuda.runtime.getDeviceCount() != 1:
    raise RuntimeError(f"verification expects one UUID-pinned CUDA device, detected={cp.cuda.runtime.getDeviceCount()}")
GPU_PROPERTIES = cp.cuda.runtime.getDeviceProperties(0)
if GPU_PROPERTIES["totalGlobalMem"] < GRANTED.budget_mib * (1 << 20):
    raise RuntimeError(f"detected VRAM is smaller than the scheduler budget: detected_bytes={GPU_PROPERTIES['totalGlobalMem']} granted_mib={GRANTED.budget_mib}")
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards_granted": GRANTED.shards, "cpus": GRANTED.cpus}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, gpu_uuid=GRANTED.device_uuids[0], gpu_name=GPU_PROPERTIES["name"].decode(), vram_bytes=GPU_PROPERTIES["totalGlobalMem"], cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), cupy=cp.__version__, gpu_stage="survey semantic coverage")

# %% [markdown]
# ### 1.3 Attempt Binding & Seed

# %%
# bind this run to its allocated attempt and verify the protocol pin
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
RNG = np.random.default_rng(run.PROJECT_SEED)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ## 2. Parameters
#
# The development attempt under verification, the handoff package and session identifiers inside it, and every tolerance are knobs from the experiment layer; a reviewer points the notebook at another attempt with `DT_DEVELOPMENT_ATTEMPT_ROOT` and re-runs.

# %%
# resolve every parameter from the layered config, then freeze the registry
LAYERS = [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"]
K = config.Registry(EXPERIMENT, LAYERS)
RUNS_ROOT = K("RUNS_ROOT", WORKSPACE / "runs", config.as_path)
DEV_ROOT = K("DEVELOPMENT_ATTEMPT_ROOT", "", note="required; the private development attempt whose receipts are verified, from DT_DEVELOPMENT_ATTEMPT_ROOT or the experiment yaml")
if not DEV_ROOT:
    raise RuntimeError("DEVELOPMENT_ATTEMPT_ROOT is required: allocate with python tools/allocate_attempt.py --study reuse_reproduction --experiment native_observatory_v1, then export DT_DEVELOPMENT_ATTEMPT_ROOT to the printed root")
DEV_ROOT = Path(DEV_ROOT)
PUBLICATION_ROOT = K("PUBLICATION_ROOT", "/data/shared/assets/digital_twin/solar_system_observatory/versions/v7_r2", config.as_path, note="the assembled publication (staging or published root) whose handoff receipts and manifest are verified")
AGENT_LOG_INDEX = K("AGENT_LOG_INDEX", "/data/groups/digital_twin/agent_logs/index.csv", config.as_path)
TELEMETRY_INTERVAL_S = K("TELEMETRY_INTERVAL_S", 2.0, float, units="s")
CONFIG_HASH = K.freeze()
KNOBS = pd.DataFrame([{"knob": name, "value": str(value)} for name, value in K.values().items()])
display(KNOBS)
print(f"resolved {len(KNOBS)} knobs, config_hash={CONFIG_HASH[:16]}, run_mode={K.run_mode}, development_attempt={DEV_ROOT}", flush=True)

# %% [markdown]
# ### 2.1 Run Directory & Telemetry

# %%
# open the run tree, apply the figure theme, and start sampling compute
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=K.run_mode, subdirs=("interface",), resolved_config_yaml=K.to_yaml())
RUN.plan_sha256 = ATTEMPT["protocol_sha256"]
THEME = figures.use_project_theme()
TEL = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
TEL.set_phase("setup")
ACCEPT = acceptance.Sheet(EXPERIMENT)
HANDOFF = PUBLICATION_ROOT / "handoff"
PUBLICATION = json.loads((HANDOFF / "publication.json").read_text(encoding="utf-8"))
SESSION_ID = PUBLICATION["source"]["session"]
SESSION_LOGS = PUBLICATION_ROOT / f"session_{SESSION_ID[:8]}"
report.defined("RUN", run_id=RUN.run_id, root=RUN.root, handoff=HANDOFF, session=SESSION_ID, session_logs=SESSION_LOGS)


def sha256_of(path: Path) -> str:
    """Stream a file's sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    """Load a receipt and print where it came from."""
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"read {path} bytes={path.stat().st_size} sha256={sha256_of(path)[:16]}", flush=True)
    return data


# %% [markdown]
# ## 3. Source Identity
#
# The owned subtrees are digested exactly as the launcher does before it freezes a native session. The current source, the retained native session and the publication identity must agree before a candidate can pass.

# %%
# digest the owned subtrees and compare with the retained session's source identity
TEL.set_phase("source_identity")
stage = report.start("SOURCE IDENTITY", subtrees=len(SUBTREES))
NOW_IDENTITY = source_identity(package_root())
ROOTS = subtree_roots()
rows = []
for name, relative in SUBTREES.items():
    files = [k for k in NOW_IDENTITY["files"] if k.startswith(relative + "/")]
    rows.append({"subtree": name, "path": str(ROOTS[name]), "files_digested": len(files)})
    stage.step(subtree=name, files=len(files))
SUBTREE_TABLE = pd.DataFrame(rows)
display(SUBTREE_TABLE)
RETAINED_IDENTITY_PATH = SESSION_LOGS / "source_identity.json"
RETAINED_IDENTITY = read_json(RETAINED_IDENTITY_PATH)
IDENTITY_ROW = {"now_sha256": NOW_IDENTITY["sha256"], "now_files": len(NOW_IDENTITY["files"]), "retained_sha256": RETAINED_IDENTITY["sha256"], "retained_files": len(RETAINED_IDENTITY["files"]), "same": NOW_IDENTITY["sha256"] == RETAINED_IDENTITY["sha256"]}
display(pd.DataFrame([IDENTITY_ROW]).T.rename(columns={0: "value"}))
RUN.write_json(RUN.dir("reports") / "source_identity_now.json", NOW_IDENTITY, role="report")
ACCEPT.record("OBS-SRC-01", "every owned subtree exists and the current, native and publication source identities agree", passed=bool((SUBTREE_TABLE["files_digested"] > 0).all()) and NOW_IDENTITY == RETAINED_IDENTITY == PUBLICATION["source"]["identity"], measured=f"{len(NOW_IDENTITY['files'])} files across {len(SUBTREES)} subtrees, identity_match={IDENTITY_ROW['same']}", evidence=str(RUN.dir("reports") / "source_identity_now.json"))
stage.done("MEASURED", now=NOW_IDENTITY["sha256"][:16], retained=RETAINED_IDENTITY["sha256"][:16], same=IDENTITY_ROW["same"])

# %% [markdown]
# ## 4. Scene & Configuration Fixity
#
# The launcher records which stage it opened and the sha256 of that stage, of the runtime configuration and of the dependency closure. Each hash is recomputed from the file it names.

# %%
# recompute the selected scene, configuration and selection-receipt hashes
TEL.set_phase("scene_fixity")
stage = report.start("SCENE FIXITY", pointer=DEV_ROOT / "outputs/scene_current.json")
LAUNCH_INPUTS = read_json(SESSION_LOGS / "workload_inputs.json")
STAGE_PATH = contained_file(PUBLICATION_ROOT, "attempt/" + PUBLICATION["stage"])
CONFIG_PATH = contained_file(PUBLICATION_ROOT, "attempt/outputs/config.json")
ORIGINAL_CONFIG = str(Path(PUBLICATION["source"]["attempt_root"]) / "outputs/config.json")
FIXITY = pd.DataFrame(
    [
        {"artifact": "stage", "path": str(STAGE_PATH), "bytes": STAGE_PATH.stat().st_size, "recorded": LAUNCH_INPUTS["scene_sha256"], "measured": sha256_of(STAGE_PATH)},
        {"artifact": "configuration", "path": str(CONFIG_PATH), "bytes": CONFIG_PATH.stat().st_size, "recorded": LAUNCH_INPUTS["dependencies"][ORIGINAL_CONFIG], "measured": sha256_of(CONFIG_PATH)},
    ]
)
# a payload file the relocation rewrote matches through its recorded before and after digests
RELOCATED = PUBLICATION["relocation"].get("rewritten", {})
FIXITY["relocated_from"] = [RELOCATED.get(str(Path(path).relative_to(PUBLICATION_ROOT / "attempt")), {}).get("before") for path in FIXITY["path"]]
FIXITY["match"] = [measured == recorded or (before == recorded and RELOCATED[str(Path(path).relative_to(PUBLICATION_ROOT / "attempt"))]["after"] == measured) for path, recorded, measured, before in zip(FIXITY["path"], FIXITY["recorded"], FIXITY["measured"], FIXITY["relocated_from"], strict=True)]
display(FIXITY[["artifact", "bytes", "match", "relocated_from", "path"]])
FIXITY_CSV = RUN.write_text(RUN.dir("reports") / "scene_fixity.csv", FIXITY.to_csv(index=False), role="table")
ACCEPT.record("OBS-SCN-01", "selected stage and runtime configuration hash as the publication session recorded", passed=bool(FIXITY["match"].all()), measured=f"{int(FIXITY['match'].sum())} of {len(FIXITY)} hashes match", evidence=str(FIXITY_CSV))
stage.done("MEASURED", matches=int(FIXITY["match"].sum()), of=len(FIXITY))

# %% [markdown]
# ## 5. Retained Receipts
#
# ### 5.1 Launch, Preflight & Connector
#
# The session's launch record, its pre-GPU maneuver preflight and the connector lifecycle check are the receipts that say the native application started from verified inputs and answered a real client.

# %%
# read the launch, maneuver preflight and connector lifecycle receipts
TEL.set_phase("receipts")
stage = report.start("SESSION RECEIPTS", session=SESSION_ID)
LAUNCH = read_json(SESSION_LOGS / "launch.json")
PREFLIGHT = read_json(SESSION_LOGS / "maneuver_preflight.json")
STATUS = read_json(SESSION_LOGS / "status.json")
MCP_LIVE = read_json(contained_file(PUBLICATION_ROOT, PUBLICATION["mcp_receipt"]))
SESSION_TABLE = pd.DataFrame(
    [
        {"receipt": "launch", "session_match": LAUNCH.get("session") == SESSION_ID, "status": LAUNCH.get("acceptance"), "detail": f"gpu={LAUNCH.get('gpu', {}).get('name')} shards={LAUNCH.get('shards')} resolution={LAUNCH.get('resolution', {}).get('value')}"},
        {"receipt": "maneuver_preflight", "session_match": True, "status": PREFLIGHT.get("status"), "detail": f"events={PREFLIGHT.get('result', {}).get('reported_events')} burns={PREFLIGHT.get('result', {}).get('applied_burns')}"},
        {"receipt": "status", "session_match": STATUS.get("session") == SESSION_ID, "status": STATUS.get("status"), "detail": f"first_frame={bool(STATUS.get('first_frame'))}"},
        {"receipt": "mcp_live", "session_match": MCP_LIVE.get("identity", {}).get("session") == SESSION_ID, "status": MCP_LIVE.get("status"), "detail": f"sdk={MCP_LIVE.get('sdk_version')} checks={len(MCP_LIVE.get('checks', []))}"},
    ]
)
display(SESSION_TABLE)
RUN.write_text(RUN.dir("reports") / "session_receipts.csv", SESSION_TABLE.to_csv(index=False), role="table")
ACCEPT.record("OBS-SES-01", "maneuver preflight passed before the GPU allocation", passed=PREFLIGHT.get("status") == "passed", measured=f"status={PREFLIGHT.get('status')}", evidence=str(SESSION_LOGS / "maneuver_preflight.json"))
ACCEPT.record("OBS-SES-02", "connector lifecycle check passed against the same session", passed=MCP_LIVE.get("status") == "passed" and bool(SESSION_TABLE.loc[3, "session_match"]), measured=f"status={MCP_LIVE.get('status')} sdk={MCP_LIVE.get('sdk_version')}", evidence=str(PUBLICATION_ROOT / PUBLICATION["mcp_receipt"]))
stage.done("MEASURED", preflight=PREFLIGHT.get("status"), mcp=MCP_LIVE.get("status"))

# %% [markdown]
# ### 5.2 Director Catalog & Console Checks
#
# The publication's controls receipt is the live `observatory.capabilities` answer of the published session: every loaded Director control with its routing and help. The console checks are the launcher's error and warning census of that session's native Console.

# %%
# read the loaded Director catalog and the session's console checks
stage = report.start("PRESENTATION", handoff=HANDOFF)
CONTROLS = read_json(HANDOFF / "controls.json")
CATALOG = CONTROLS["capabilities"]["presentation"]["controls"]
CHECKS = {"loaded_buttons": len(CATALOG), "empty_help": sum(1 for c in CATALOG if not c.get("help")), "sections": len({c["section"] for c in CATALOG}), "actions": len(CONTROLS["capabilities"]["actions"]), "mcp_commands": len(CONTROLS["capabilities"]["commands"])}
CHECK_TABLE = pd.DataFrame([{"check": k, "value": v} for k, v in CHECKS.items()])
display(CHECK_TABLE)
CONSOLE_RECEIPTS = sorted((SESSION_LOGS / "console_checks").glob("*/result.json"))
CONSOLE = read_json(CONSOLE_RECEIPTS[-1]) if CONSOLE_RECEIPTS else {}
COUNTS = CONSOLE.get("counts", {})
CONSOLE_ROW = {"errors": int(COUNTS.get("error", -1)), "warnings": int(COUNTS.get("warning", -1)), "status": CONSOLE.get("status"), "receipts": len(CONSOLE_RECEIPTS), "session": CONSOLE.get("session")}
display(pd.DataFrame([CONSOLE_ROW]).T.rename(columns={0: "value"}))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].bar(["loaded buttons", "sections", "actions", "mcp commands", "empty help"], [CHECKS["loaded_buttons"], CHECKS["sections"], CHECKS["actions"], CHECKS["mcp_commands"], CHECKS["empty_help"]], color=figures.ACCENT)
axes[0].set_title("Director catalog of the published session")
axes[0].tick_params(axis="x", labelrotation=20)
axes[1].bar(["errors", "warnings"], [max(CONSOLE_ROW["errors"], 0), max(CONSOLE_ROW["warnings"], 0)], color=[figures.ACCENT, "#e5c07b"])
axes[1].set_title("Console check counts")
figures.publish(fig, RUN.dir("figures") / "presentation_console.png", subject="loaded Director controls, sections, actions and MCP commands of the published session, with its Console error and warning counts", sidecar={"run_id": RUN.run_id, **CHECKS, **CONSOLE_ROW})
ACCEPT.record("OBS-PRE-01", "every loaded Director control carries help and the catalog belongs to the published session", passed=CHECKS["empty_help"] == 0 and CONTROLS["capabilities"]["session"] == SESSION_ID, measured=f"{CHECKS['loaded_buttons']} loaded, {CHECKS['empty_help']} without help, session_match={CONTROLS['capabilities']['session'] == SESSION_ID}", evidence=str(HANDOFF / "controls.json"))
ACCEPT.record("OBS-CON-01", "the latest console check of the published session records zero errors", passed=CONSOLE_ROW["errors"] == 0, measured=f"errors={CONSOLE_ROW['errors']} warnings={CONSOLE_ROW['warnings']} status={CONSOLE_ROW['status']}", evidence=str(CONSOLE_RECEIPTS[-1]) if CONSOLE_RECEIPTS else "none")
stage.done("MEASURED", buttons=CHECKS["loaded_buttons"], errors=CONSOLE_ROW["errors"], warnings=CONSOLE_ROW["warnings"])

# %% [markdown]
# ### 5.3 Component Suite Lanes
#
# The package names exactly one complete receipt per interpreter lane. Every lane must pass without errors on the unchanged source and tests being verified; targeted probes and older source receipts cannot substitute for a complete lane.

# %%
# validate all declared component suite lanes against this exact source and test tree
stage = report.start("COMPONENT SUITE", root=PUBLICATION_ROOT / "component_suite")
SUITE_DIRECTORIES = [PUBLICATION_ROOT / item["package_directory"] for item in PUBLICATION["component_suites"]]
SUITE_ROWS = checked_suites(SUITE_DIRECTORIES, NOW_IDENTITY, suite_test_identity(TEAM_ROOT))
SUITES = pd.DataFrame(SUITE_ROWS)
display(SUITES)
SUITES_CSV = RUN.write_text(RUN.dir("reports") / "component_suite_lanes.csv", SUITES.to_csv(index=False), role="table")
fig, ax = plt.subplots(figsize=(9, 3.6))
SUITES.set_index("lane")[["tests", "failures", "errors", "skips"]].plot.bar(ax=ax)
ax.set_yscale("symlog")
ax.set_title("Complete component suites on the publication source")
figures.publish(fig, RUN.dir("figures") / "component_suite_lanes.png", subject="tests, failures, errors and skips of the three complete suites on the same unchanged source", sidecar={"run_id": RUN.run_id, "lanes": SUITE_ROWS})
ACCEPT.record("OBS-CMP-01", "every required complete lane passed without errors on identical source and tests", passed=True, measured=f"lanes={len(SUITES)} failures={SUITES['failures'].sum()} errors={SUITES['errors'].sum()}", evidence=str(SUITES_CSV))
stage.done("MEASURED", lanes=len(SUITES), failures=SUITES["failures"].sum(), errors=SUITES["errors"].sum())

# %% [markdown]
# ## 6. Requirement Ledger
#
# The handoff package carries the OBS-00 to OBS-21 ledger with six independent status axes per requirement. It is displayed as a matrix so a reader sees at once what is implemented, what was loaded and tested, and what remains unaccepted and unpublished.

# %%
# tabulate and plot the requirement ledger
TEL.set_phase("ledger")
stage = report.start("REQUIREMENT LEDGER", path=HANDOFF / "requirements.json")
LEDGER = read_json(HANDOFF / "requirements.json")
AXES = ["implemented", "loaded", "component", "native", "accepted", "published"]
LEDGER_ROWS = []
for item in report.track(stage, LEDGER["requirements"], every=4):
    LEDGER_ROWS.append({"id": item["id"], "title": item["title"], **{axis: item["status_axes"].get(axis, "") for axis in AXES}})
LEDGER_TABLE = pd.DataFrame(LEDGER_ROWS)
display(LEDGER_TABLE)
RUN.write_text(RUN.dir("reports") / "requirement_ledger.csv", LEDGER_TABLE.to_csv(index=False), role="table")


def axis_score(text: str) -> float:
    """Map a status phrase to a coarse level for the matrix: yes 1, partial or bounded 0.5, no or not applicable 0."""
    lowered = str(text).lower()
    if lowered.startswith("yes") or lowered.startswith("passed") or lowered.startswith("fresh"):
        return 1.0
    if lowered.startswith("no") or lowered.startswith("not applicable"):
        return 0.0
    return 0.5


MATRIX = np.array([[axis_score(row[axis]) for axis in AXES] for row in LEDGER_ROWS])
fig, ax = plt.subplots(figsize=(8, 0.42 * len(LEDGER_ROWS) + 1.5))
image = ax.imshow(MATRIX, cmap="Greens", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(AXES)))
ax.set_xticklabels(AXES)
ax.set_yticks(range(len(LEDGER_ROWS)))
ax.set_yticklabels([row["id"] for row in LEDGER_ROWS])
ax.set_title("OBS requirement status axes: yes 1, partial 0.5, no 0")
fig.colorbar(image, ax=ax, fraction=0.03)
figures.publish(fig, RUN.dir("figures") / "requirement_ledger.png", subject="coarse status level per OBS requirement and axis, from the handoff ledger", sidecar={"run_id": RUN.run_id, "source": str(HANDOFF / "requirements.json"), "levels": MATRIX.tolist(), "ids": [row["id"] for row in LEDGER_ROWS], "axes": AXES})
PUBLISHED_YES = int(sum(1 for row in LEDGER_ROWS if str(row["published"]).lower().startswith("yes")))
ACCEPT.record("OBS-LED-01", "ledger covers OBS-00 through OBS-21 with six axes each", passed=len(LEDGER_ROWS) == 22 and all(all(row[axis] for axis in AXES) for row in LEDGER_ROWS), measured=f"{len(LEDGER_ROWS)} requirements, {PUBLISHED_YES} with a published axis of yes", evidence=str(RUN.dir("reports") / "requirement_ledger.csv"))
stage.done("MEASURED", requirements=len(LEDGER_ROWS), published=PUBLISHED_YES)

# %% [markdown]
# ## 7. Mission Ledger & Survey Coverage
#
# The mission archive the publication carries is the connected VERITAS H trajectory: ascent, three solved legs, two station dwells and the captured coast. Its retained propellant metadata, the per-leg delta-v against the declared allocation lines and the boundary gaps between segments are read from the archive; the survey sweep's component coverage is read from the CSV the recorder wrote beside the sequence. Every number below is the archive's or the CSV's, not a recomputation.

# %%
# read the mission archive summary, the propellant gate and the segment boundaries
TEL.set_phase("mission")
ARCHIVE_PATH = PUBLICATION_ROOT / "attempt" / PUBLICATION["mission"]["archive"]
stage = report.start("MISSION LEDGER", archive=ARCHIVE_PATH)
ARCHIVE = read_json(ARCHIVE_PATH)
# each segment kind names its own boundary events: the ascent launch and separation, a leg its start and arrival, a dwell or the coast its start and end
SEGMENT_START_EVENTS, SEGMENT_END_EVENTS = ("start_utc", "launch_utc"), ("end_utc", "arrival_utc", "separation_utc")


def segment_row(seg):
    start = next(key for key in SEGMENT_START_EVENTS if key in seg["events"])
    end = next(key for key in SEGMENT_END_EVENTS if key in seg["events"])
    return {"segment": seg["name"], "owner": seg["owner"], "start_et": seg["start_et"], "end_et": seg["end_et"], "start_event": start.removesuffix("_utc"), "start_utc": seg["events"][start], "end_event": end.removesuffix("_utc"), "end_utc": seg["events"][end], "samples": seg["samples"]}


SEGMENTS = pd.DataFrame([segment_row(seg) for seg in ARCHIVE["segments"]])
display(SEGMENTS)
LEGS = pd.DataFrame([{"leg": name, "delta_v_m_s": leg["inspector_m_s"], "propellant_kg": leg["propellant_used_kg"], **{f"line_{line}": alloc["m_s"] for line, alloc in leg["allocations"].items()}, "within_allocation": all(alloc["within"] for alloc in leg["allocations"].values())} for name, leg in ARCHIVE["summary"]["legs"].items()])
display(LEGS)
BOUNDARIES = pd.DataFrame(ARCHIVE["boundaries"])
display(BOUNDARIES)
PROPELLANT = ARCHIVE["propellant"]
display(pd.DataFrame([{k: v for k, v in PROPELLANT.items() if not isinstance(v, dict | list)}]).T.rename(columns={0: "value"}))
RUN.write_text(RUN.dir("reports") / "mission_segments.csv", SEGMENTS.to_csv(index=False), role="table")
RUN.write_text(RUN.dir("reports") / "mission_legs.csv", LEGS.to_csv(index=False), role="table")
RUN.write_text(RUN.dir("reports") / "mission_boundaries.csv", BOUNDARIES.to_csv(index=False), role="table")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].bar(LEGS["leg"], LEGS["delta_v_m_s"], color=[figures.ACCENT if w else "#e5c07b" for w in LEGS["within_allocation"]])
line_columns = [c for c in LEGS.columns if c.startswith("line_")]
axes[0].scatter(LEGS["leg"], LEGS[line_columns].sum(axis=1), color="#ff6b6b", zorder=3, label="declared allocation lines")
axes[0].set_ylabel("delta-v, m/s")
axes[0].set_title("Solved leg delta-v against the declared lines")
axes[0].legend()
axes[1].bar(BOUNDARIES["boundary"], BOUNDARIES["position_gap_m"], color=figures.ACCENT)
axes[1].set_yscale("symlog")
axes[1].set_ylabel("position gap, m")
axes[1].set_title("Segment boundary gaps")
axes[1].tick_params(axis="x", labelrotation=30)
figures.publish(fig, RUN.dir("figures") / "mission_ledger.png", subject="solved inspector delta-v per leg against the declared allocation lines, and the position gap at every segment boundary of the mission archive", sidecar={"run_id": RUN.run_id, "archive": str(ARCHIVE_PATH), "legs": LEGS.to_dict(orient="records"), "boundaries": BOUNDARIES.to_dict(orient="records"), "propellant": {k: v for k, v in PROPELLANT.items() if not isinstance(v, dict | list)}})
print(f"Mission propellant metadata retained for provenance; fuel use is not a demo acceptance gate, source={ARCHIVE_PATH}", flush=True)
ACCEPT.record("OBS-MIS-02", "every leg's allocation status is disclosed in the archive summary", passed="within_allocation" in ARCHIVE["summary"] and bool(ARCHIVE["summary"].get("disclosure")), measured=f"within_allocation={ARCHIVE['summary']['within_allocation']}; {sum(1 for w in LEGS['within_allocation'] if not w)} leg(s) over their line", evidence=str(RUN.dir("reports") / "mission_legs.csv"))
stage.done("MEASURED", segments=len(SEGMENTS), legs=len(LEGS), sufficient=PROPELLANT["sufficient"])

# %% [markdown]
# ### 7.1 Survey Coverage
#
# Each configured target needs a completed survey with every requested frame retained, or an earlier accepted encounter-completion receipt with matching branch identity. Verify the sequence identity, coverage table hashes, all frame-manifest hashes and every captured buffer. Recompute the target's semantic pixel counts on CUDA and compare every retained frame and component with the coverage table. Historical survey source identities remain explicit; this does not claim they were recorded by the new publication session.

# %%
# verify and display every target's full survey evidence from the package
SURVEY_ROWS = []
SURVEY_BUFFER_RECEIPTS = []
for item in PUBLICATION["surveys"]:
    print(f"Survey verification starting target={item['target']} directory={item['package_directory']}", flush=True)
    survey = checked_sweep(PUBLICATION_ROOT / item["package_directory"], PUBLICATION_ROOT / PUBLICATION["survey_evidence_root"], item["minimum_components"], source_attempt=PUBLICATION["source"]["attempt_root"])
    if survey["manifest_sha256"] != item["manifest_sha256"] or survey["coverage_sha256"] != item["coverage_sha256"]:
        raise ValueError(f"survey identity differs from the declared publication: {item['target']}")
    buffer_receipt = verify_sequence_coverage(PUBLICATION_ROOT / item["package_directory"], PUBLICATION_ROOT / PUBLICATION["survey_evidence_root"], source_attempt=PUBLICATION["source"]["attempt_root"])
    buffer_path = RUN.write_json(RUN.dir("reports") / f"survey_{item['target']}_buffer_verification.json", buffer_receipt, role="report")
    SURVEY_BUFFER_RECEIPTS.append({"target": item["target"], "path": str(buffer_path), "sha256": sha256_of(buffer_path)})
    SURVEY_ROWS.append({key: value for key, value in survey.items() if key != "files"})
    summary_path = PUBLICATION_ROOT / item["package_directory"] / "coverage_summary.csv"
    summary = pd.read_csv(summary_path)
    display(summary)
    RUN.write_text(RUN.dir("reports") / f"survey_{item['target']}_coverage.csv", summary.to_csv(index=False), role="table")
    fig, ax = plt.subplots(figsize=(11, 0.35 * len(summary) + 1.5))
    ax.barh(summary["component"], summary["frames_resolved"], color=figures.ACCENT)
    ax.set_xlabel(f"Frames resolving the component, of {survey['frames']} retained")
    ax.set_title(f"{survey['target']} survey coverage")
    ax.invert_yaxis()
    figures.publish(fig, RUN.dir("figures") / f"survey_{item['target']}_coverage.png", subject=f"{survey['target']} component coverage from the complete hashed survey", sidecar={"run_id": RUN.run_id, "survey": SURVEY_ROWS[-1], "components": summary.to_dict(orient="records")})
# a release that omits every survey by decision still yields the columns the acceptance reads
SURVEYS = pd.DataFrame(SURVEY_ROWS) if SURVEY_ROWS else pd.DataFrame(columns=["target", "resolved_components"])
display(SURVEYS)
SURVEYS_CSV = RUN.write_text(RUN.dir("reports") / "survey_acceptance.csv", SURVEYS.to_csv(index=False), role="table")
OMITTED = {item["target"]: item["reason"] for item in PUBLICATION.get("omitted_surveys", [])}
TARGETS_MATCH = sorted(SURVEYS["target"].tolist() + list(OMITTED)) == sorted(PUBLICATION["required_targets"]) and all(OMITTED.values())
ACCEPT.record("OBS-COV-01", "each configured target has a complete hashed survey whose actual CUDA pixel counts match every coverage row, or an omission naming its decision", passed=TARGETS_MATCH, measured=f"targets={SURVEYS['target'].tolist()} resolved_components={SURVEYS['resolved_components'].tolist()} omitted={OMITTED}", evidence=str(SURVEYS_CSV))

# %% [markdown]
# ## 8. Publication Manifest & Log Receipts
#
# The publication manifest accounts for every candidate file and all bytes are re-hashed, including large raw inputs and scientific buffers. Closed implementation logs are inputs to this proof; this verification session's own log is closed afterwards and bound separately to the forge request, avoiding a circular dependency.

# %%
# verify the exact package inventory and complete file digests, then its closed implementation logs
TEL.set_phase("manifest")
stage = report.start("PUBLICATION MANIFEST", path=HANDOFF / "manifest.json")
MANIFEST = verify_publication(PUBLICATION_ROOT)
verified = MANIFEST["count"]
MANIFEST_TABLE = pd.DataFrame([{"path": relative, "bytes": item["bytes"], "verdict": "match"} for relative, item in MANIFEST["files"].items()])
display(MANIFEST_TABLE["verdict"].value_counts().to_frame("count"))
MANIFEST_REPORT = RUN.write_text(RUN.dir("reports") / "publication_manifest_verification.csv", MANIFEST_TABLE.to_csv(index=False), role="table")
ACCEPT.record("OBS-MAN-01", "every package file has a full matching digest and no unmanifested payload is present", passed=True, measured=f"{verified} files and {MANIFEST['bytes']} bytes verified; no size exclusions", evidence=str(MANIFEST_REPORT))
INDEX_ROWS = list(csv.DictReader(AGENT_LOG_INDEX.open(encoding="utf-8")))
INDEXED = {(row["log_path"], row["sha256"]) for row in INDEX_ROWS if row.get("ended_pacific")}
LOG_ROWS = []
for item in PUBLICATION["closed_agent_logs"]:
    stage.step(log=item["package_path"], completed=len(LOG_ROWS), total=len(PUBLICATION["closed_agent_logs"]), sha256=item["sha256"])
    path = contained_file(PUBLICATION_ROOT, item["package_path"])
    digest = sha256_of(path)
    index_row = item["index_row"]
    # the packaged copy is the redacted log, so it matches its own package digest while the index keeps the closed log's
    LOG_ROWS.append({"log": path.name, "sha256_matches_publication": digest == item.get("package_sha256", item["sha256"]), "indexed": (item["path"], item["sha256"]) in INDEXED, "retained_index_matches": index_row["log_path"] == item["path"] and index_row["sha256"] == item["sha256"] and bool(index_row["ended_pacific"])})
LOGS_TABLE = pd.DataFrame(LOG_ROWS)
display(LOGS_TABLE)
LOG_REPORT = RUN.write_text(RUN.dir("reports") / "closed_agent_logs.csv", LOGS_TABLE.to_csv(index=False), role="table")
ACCEPT.record("OBS-LOG-01", "closed implementation logs are retained, unchanged and indexed", passed=bool(LOGS_TABLE[["sha256_matches_publication", "indexed", "retained_index_matches"]].all().all()) if not LOGS_TABLE.empty else False, measured=f"{len(LOGS_TABLE)} logs, {int(LOGS_TABLE['indexed'].sum()) if not LOGS_TABLE.empty else 0} indexed", evidence=str(LOG_REPORT))
stage.done("MEASURED", verified=verified, bytes=MANIFEST["bytes"], logs=len(LOGS_TABLE))

# %% [markdown]
# ## 9. Acceptance & Close-Out
#
# ### 9.1 Acceptance Sheet
#
# Green here means the publication is intact and internally consistent, the mission archive carries its trajectory and source disclosure, and the survey sweep covered its components. The ledger above reports every requirement on its own axes; green here is not an acceptance of any axis it leaves open.

# %%
# write the acceptance sheet and its figure
TEL.set_phase("acceptance")
stage = report.start("ACCEPTANCE", criteria=len(ACCEPT.criteria))
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
table = ACCEPT.frame()
display(table)
palette = {"PASS": figures.ACCENT, "FAIL": "#ff6b6b", "BLOCKED": "#e5c07b"}
fig, ax = plt.subplots(figsize=(11, max(2.8, 0.62 * len(table))))
ax.barh(table["id"], [1] * len(table), color=[palette[v] for v in table["verdict"]])
for position, (_, row) in enumerate(table.iterrows()):
    ax.text(0.02, position, f"{row['verdict']}  {row['measured'][:76]}", va="center", fontsize=8, color="#121212" if row["verdict"] == "PASS" else "#e8e8e8")
ax.set_xticks([])
ax.invert_yaxis()
ax.set_title(f"{EXPERIMENT} acceptance, {ACCEPT.counts['PASS']} pass, {ACCEPT.counts['FAIL']} fail, {ACCEPT.counts['BLOCKED']} blocked")
figures.publish(fig, RUN.dir("figures") / "acceptance.png", subject="verdict and measurement for every acceptance criterion of this verification", sidecar={"run_id": RUN.run_id, "green": ACCEPT.green, "counts": ACCEPT.counts})
stage.done("MEASURED", green=ACCEPT.green, **ACCEPT.counts)

# %% [markdown]
# ### 9.2 Run Manifest, Compute & Summary

# %%
# write the artifact manifest, stop sampling, and close the run
stage = report.start("MANIFEST OUT", artifacts=len(RUN.artifacts))
MANIFEST_ROWS = pd.DataFrame(RUN.manifest_rows())
MANIFEST_OUT = RUN.write_text(RUN.dir("reports") / "artifact_manifest.csv", MANIFEST_ROWS.to_csv(index=False), role="manifest", register=False)
stage.done("MEASURED", artifacts=len(MANIFEST_ROWS), manifest=MANIFEST_OUT.name)
stage = report.start("COMPUTE", interval_s=TELEMETRY_INTERVAL_S)
TEL.set_phase("close-out")
COMPUTE = TEL.stop()
COMPUTE_PARQUET = TEL.write(RUN.dir("reports") / "compute_samples.parquet")
RUN.register(COMPUTE_PARQUET, role="telemetry")
if COMPUTE.empty:
    stage.done("SKIPPED", reason="the notebook completed inside one sampling interval")
else:
    fig = figures.compute_plot(COMPUTE, title=f"Compute usage across {EXPERIMENT}, {len(COMPUTE)} samples at {TELEMETRY_INTERVAL_S:.0f} s")
    figures.publish(fig, RUN.dir("figures") / "compute_usage.png", subject="CPU, RAM, disk and network across the whole notebook by phase", sidecar={"run_id": RUN.run_id, "samples": len(COMPUTE), "phases": sorted(COMPUTE["phase"].unique().tolist())})
    PHASE_TABLE = perf.phase_table(COMPUTE)
    RUN.write_text(RUN.dir("reports") / "phase_compute.csv", PHASE_TABLE.to_csv(index=False), role="table")
    stage.done("MEASURED", samples=len(COMPUTE), peak_cpu_pct=float(COMPUTE["cpu_pct"].max()))
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "run_mode": K.run_mode, "attempt": ATTEMPT["attempt_id"], "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "source_identity_now": NOW_IDENTITY["sha256"], "source_identity_retained": RETAINED_IDENTITY["sha256"], "scene_hashes_match": bool(FIXITY["match"].all()), "loaded_buttons": CHECKS["loaded_buttons"], "console_errors": CONSOLE_ROW["errors"], "console_warnings": CONSOLE_ROW["warnings"], "requirements": len(LEDGER_ROWS), "mission_propellant_sufficient": bool(PROPELLANT["sufficient"]), "survey_components_resolved": dict(zip(SURVEYS["target"], SURVEYS["resolved_components"], strict=True)), "survey_buffer_receipts": SURVEY_BUFFER_RECEIPTS, "gpu_uuid": GRANTED.device_uuids[0], "cupy": cp.__version__, "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(), "manifest_verified": verified, "manifest_bytes_verified": MANIFEST["bytes"], "publication_manifest_sha256": sha256_of(HANDOFF / "manifest.json"), "elapsed_s": ELAPSED_S}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([{k: v for k, v in SUMMARY.items() if not isinstance(v, dict)}]).T.rename(columns={0: "value"}))
CLOSE_STATUS = "MEASURED" if ACCEPT.green else ("FAILED" if ACCEPT.counts["FAIL"] else "BLOCKED")
print(f"[{EXPERIMENT} done] status={CLOSE_STATUS} green={ACCEPT.green} artifacts={len(RUN.artifacts)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}", flush=True)
