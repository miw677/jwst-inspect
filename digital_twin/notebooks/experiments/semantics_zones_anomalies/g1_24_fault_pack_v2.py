# %% [markdown]
# # 1. Fault Pack V2
# Assemble the G1-24 fault pack v2 for JWST from runs of record already gated or approved, rerunning no physics: the crater, C3 figure, perforation, tear and combined anomaly scenes, the sunshield thermal run, the impact environment, the leak plume, the inspector temporal faults and the MLI damage run.
#
# ## Contents
# - [1. Fault Pack V2](#1-fault-pack-v2)
# - [2. Source & Reproducibility](#2-source--reproducibility)
# - [3. Stage Evidence](#3-stage-evidence)
# - [4. Truth & Captures](#4-truth--captures)
# - [5. Family Table](#5-family-table)
# - [6. Benchmark & Media](#6-benchmark--media)
# - [7. Publication Staging & Compute](#7-publication-staging--compute)
#
# **Goal:** one pack in which every family row carries its physical severity and recurrence band, the provenance of every parameter, the gate results read from each stage's own gates tables, its approval state, its observability per channel read from each scene's own tables, and its named gaps.
# **Deliverables:** the family table, per-parameter provenance, validation-gate reports, channel observability, the spatial-mask and pair indexes from the scenes' own captures, event truth, a plausibility report, an observability benchmark, media with sidecars, a manifest and the reproduction record.
# **Acceptance:** every number comes from a stage table and cites it, stopped lanes and not-applicable families appear as rows with their reasons, and no published file names a private path.

# %% [markdown]
# ## 2. Source & Reproducibility
# Name every stage by attempt. A stage is read from its sealed record when the seal exists and from its attempt otherwise; either way the pack cites the sealed record path.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs used to assemble the pack.

# %%
# Load the libraries this experiment uses, each with its role.
import hashlib  # hash capture files while they are read
import io  # load arrays from bytes already read for hashing
import json  # read stage records and write pack documents
import os  # read documented run parameters
import re  # parse the decisions log and private execution paths
import shutil  # copy stage tables, figures and scenes into the pack
import subprocess  # read the package commit
import sys  # report the interpreter
import time  # stamp records and report elapsed time
from concurrent.futures import ThreadPoolExecutor  # overlap capture reads with device statistics
from pathlib import Path  # manage project and artifact paths

import cupy as cp  # mask and pair statistics on the allocated GPU
import matplotlib.pyplot as plt  # benchmark and compute figures
import numpy as np  # bridge buffers and tables
import pandas as pd  # pack tables
import psutil  # CPU, memory, disk and network samples
import yaml  # read the stage map and registries
from IPython.display import display  # show pack tables in the executed notebook
from tqdm.auto import tqdm  # report loop progress

import dtlib  # locate the installed personal package
from dtlib import fault_pack as fp  # atomic writes, hashing, run resolution and private-path checks
from dtlib import publication, telemetry  # custody scan for private paths and the background compute sampler

print(f"[G1-24 pack v2 imports] numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} yaml={yaml.__version__} psutil={psutil.__version__} python={sys.version.split()[0]}", flush=True)
print(f"[G1-24 pack v2 imports] dtlib={Path(dtlib.__file__).parent}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob is read from the environment with its documented default; the stage attempts are named per run and never defaulted.

# %%
# Resolve the run parameters and assert the scheduled GPU.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
STUDY, EXPERIMENT = "semantics_zones_anomalies", "g1_24_fault_pack_v2"
SEED = int(os.environ.get("DT_SEED", "50"))
if not os.environ.get("DT_FAULT_PACK_STAGE_ATTEMPTS"):
    raise RuntimeError("name the stage runs with DT_FAULT_PACK_STAGE_ATTEMPTS, one '<stage> <attempt root>' per line")
STAGE_LIST = Path(os.environ["DT_FAULT_PACK_STAGE_ATTEMPTS"])
STAGE_MAP_PATH = PACKAGE_ROOT / os.environ.get("DT_FAULT_PACK_STAGES", "config/damage/fault_pack_v2_stages.yaml")
DECISIONS_LOG = Path(os.environ.get("DT_DECISIONS_LOG", "/data/groups/digital_twin/decisions.md"))
RECORDS_ROOT = Path(os.environ.get("DT_RECORDS_ROOT", "/data/groups/digital_twin/records"))
BUFFER_RECORDS = [s for s in os.environ.get("DT_FAULT_PACK_BUFFER_RECORDS", "snapshots_20261008").split(",") if s]  # snapshot folders holding the render buffers that a stage's sealed record omits
RELEASE_LABELS = os.environ.get("DT_FAULT_PACK_RELEASE_LABELS", "")  # labels folder of the published anomaly release whose repeat verdicts mark marginal masks; empty leaves masks unmarked
DELIVERABLE, VERSION = os.environ.get("DT_FAULT_PACK_DELIVERABLE", "fault_pack"), os.environ.get("DT_FAULT_PACK_VERSION", "v2")
TEST_ITEMS = int(os.environ.get("DT_FAULT_PACK_TEST_ITEMS", "8"))
IO_WORKERS = int(os.environ.get("DT_FAULT_PACK_IO_WORKERS", "8"))
PAIR_CHANGE_THRESHOLD = float(os.environ.get("G1_24V2_PAIR_CHANGE_THRESHOLD", "0"))
COPY_SCENES = os.environ.get("DT_FAULT_PACK_COPY_SCENES", "1") == "1"
QUOTE_CHARS = int(os.environ.get("DT_DECISION_QUOTE_CHARS", "400"))
POLL_S = float(os.environ.get("DT_FAULT_POLL_S", "15"))
EXPECTED_GPUS = int(os.environ.get("G1_24_EXPECTED_GPUS", "1"))
PUBLISHED_ROOTS = tuple(os.environ.get("DT_PUBLISHED_INPUT_ROOTS", "/data/shared/assets:/data/shared/raw:/data/shared/datasets:/data/shared/checkpoints").split(":"))
PUBLICATION_TEXT_MAX_BYTES = int(os.environ.get("PUBLICATION_TEXT_MAX_BYTES", str(64 << 20)))

if RUN_MODE not in {"full", "test"}:
    raise ValueError(f"DT_RUN_MODE must be full or test, received {RUN_MODE!r}")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("capture statistics run on the GPU and require the notebook kernel inside a Slurm GPU allocation")
if cp.cuda.runtime.getDeviceCount() != EXPECTED_GPUS:
    raise RuntimeError(f"detected {cp.cuda.runtime.getDeviceCount()} CUDA devices, expected G1_24_EXPECTED_GPUS={EXPECTED_GPUS}")
if not os.environ.get("DT_ATTEMPT_ROOT"):
    raise RuntimeError("allocate the attempt with tools/allocate_attempt.py and pass DT_ATTEMPT_ROOT")
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
PACK = OUTPUT_ROOT / DELIVERABLE
FIGURE_ROOT = OUTPUT_ROOT / "figures"
MEDIA_ROOT = PACK / "media"
for folder in tqdm((PACK, FIGURE_ROOT, MEDIA_ROOT, PACK / "gates", PACK / "tables"), desc="Output folders"):
    folder.mkdir(parents=True, exist_ok=True)
device = cp.cuda.runtime.getDeviceProperties(0)
device_name = device["name"].decode() if isinstance(device["name"], bytes) else device["name"]
started = time.perf_counter()
print(f"[G1-24 pack v2 GPU] job={os.environ['SLURM_JOB_ID']} device={device_name} vram_gib={device['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} visible={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}", flush=True)
print(f"[G1-24 pack v2 start] mode={RUN_MODE} attempt={ATTEMPT_ROOT.name} stage_map={STAGE_MAP_PATH.relative_to(PACKAGE_ROOT)} test_items={TEST_ITEMS} io_workers={IO_WORKERS} copy_scenes={COPY_SCENES}", flush=True)

# %% [markdown]
# #### 2.2.1 Compute Sampling
# Sample CPU, memory, disk, network and the device for the compute figure.

# %%
# Start the compute sampler.
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[G1-24 pack v2 compute] sampling every {POLL_S} s; cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f} phase={sampler.phase}", flush=True)

# %% [markdown]
# ### 2.3 Stage Map, Registries & Decisions
# Read the stage map, both v3 registries and their basis, and index the decisions log so every approval and stopping reason is quoted from it.

# %%
# Load the stage map, registries, basis and decisions log.
stage_map = yaml.safe_load(STAGE_MAP_PATH.read_text(encoding="utf-8"))
basis = yaml.safe_load((PACKAGE_ROOT / stage_map["registry_basis"]).read_text(encoding="utf-8"))
registries = {target: yaml.safe_load((PACKAGE_ROOT / stage_map["registry"].format(target=target)).read_text(encoding="utf-8")) for target in stage_map["targets"]}
TARGET = stage_map["assembled_target"]
DECISION_LINE = re.compile(r"^- (\d{4}-\d{2}-\d{2}) (D-[a-z0-9]+-\d+) (.*)$")
decisions = {m.group(2): {"date": m.group(1), "text": m.group(3)} for m in (DECISION_LINE.match(line) for line in DECISIONS_LOG.read_text(encoding="utf-8").splitlines()) if m}


def quote(decision_id):
    """The decisions-log line for one decision, bounded for tables."""
    if decision_id not in decisions:
        raise KeyError(f"{decision_id} is cited by the stage map but is absent from {DECISIONS_LOG}")
    entry = decisions[decision_id]
    return f"{entry['date']} {decision_id} {entry['text'][:QUOTE_CHARS]}"


cited = sorted({d for group in stage_map["approvals"].values() for d in (a["decision"] for a in group)} | {d for lane in stage_map["stopped_lanes"] for d in lane["decisions"]}
               | {g["decision"] for g in stage_map["recurrence_gaps"].values()} | set(stage_map["not_rendered_targets"].values()) | {stage_map["cap_decision"]})
missing_decisions = [d for d in cited if d not in decisions]
if missing_decisions:
    raise RuntimeError(f"stage map cites decisions absent from the log: {missing_decisions}")
for target, registry in tqdm(registries.items(), desc="Registries"):
    print(f"[G1-24 pack v2 registry] target={target} schema={registry['schema']} status={registry['status']} visual={len(registry['families']['visual'])} temporal={len(registry['families']['temporal'])} basis_sha={registry['generated_by']['basis']['sha256'][:12]}", flush=True)
print(f"[G1-24 pack v2 decisions] log_entries={len(decisions)} cited={len(cited)} stages={len(stage_map['stages'])} stopped_lanes={len(stage_map['stopped_lanes'])}", flush=True)

# %% [markdown]
# ### 2.4 Input Runs
# Resolve each named stage, read its run mode and commit from its own summary, and refuse an unknown stage. A pending stage may be absent in test mode only.

# %%
# Resolve every stage attempt.
named = {}
for line in STAGE_LIST.read_text(encoding="utf-8").splitlines():
    if line.strip() and not line.lstrip().startswith("#"):
        stage, attempt = line.split()
        if stage not in stage_map["stages"]:
            raise RuntimeError(f"{STAGE_LIST} names unknown stage {stage!r}; the stage map defines {sorted(stage_map['stages'])}")
        named[stage] = Path(attempt)
stages = {}
for stage, spec in tqdm(stage_map["stages"].items(), desc="Stages"):
    if stage not in named:
        if spec.get("pending") and RUN_MODE == "test":
            stages[stage] = {"stage": stage, "present": False, "pending": spec["pending"], "experiment": spec["experiment"]}
            print(f"[G1-24 pack v2 input] stage={stage} pending, absent in test mode: {spec['pending']}", flush=True)
            continue
        raise RuntimeError(f"stage {stage} ({spec['experiment']}) is not named in {STAGE_LIST}; a full run assembles every stage")
    attempt_json = json.loads((named[stage] / "attempt.json").read_text(encoding="utf-8")) if (named[stage] / "attempt.json").is_file() else {}
    run = fp.resolve_run(named[stage], RECORDS_ROOT, attempt_json.get("study", STUDY))
    if attempt_json.get("experiment") not in (None, spec["experiment"]):
        raise RuntimeError(f"stage {stage} expects {spec['experiment']} but {run['run_id']} is {attempt_json.get('experiment')}")
    summary = json.loads((run["root"] / "outputs" / "run_summary.json").read_text(encoding="utf-8"))
    executor = sorted((run["root"] / "outputs" / "runs").glob("*/reports/run_summary.json"))
    executed = json.loads(executor[0].read_text(encoding="utf-8")) if executor else {}
    run_mode = summary.get("run_mode") or summary.get("mode") or executed.get("run_mode") or "unrecorded"
    stages[stage] = {**run, "stage": stage, "present": True, "experiment": spec["experiment"], "study": attempt_json.get("study", STUDY), "run_mode": run_mode,
                     "commit": summary.get("commit") or summary.get("head") or executed.get("commit") or attempt_json.get("source", {}).get("commit") or "unrecorded", "summary": summary, "tables": run["root"] / "outputs" / "tables"}
    print(f"[G1-24 pack v2 input] stage={stage} run={run['run_id']} sealed={run['sealed']} run_mode={run_mode} commit={str(stages[stage]['commit'])[:12]} job={summary.get('job', executed.get('slurm_job_id', 'unrecorded'))}", flush=True)
EXECUTION_ROOTS = sorted({str(s["root"].parent) for s in stages.values() if s["present"] and not s["sealed"]})
print(f"[G1-24 pack v2 inputs] present={sum(s['present'] for s in stages.values())} pending={sum(not s['present'] for s in stages.values())} unsealed={sum(s['present'] and not s['sealed'] for s in stages.values())}", flush=True)

# %% [markdown]
# #### 2.4.1 Public Paths
# Every execution path written into the pack is replaced by the sealed record path the run will carry, so a published table never names private scratch.

# %%
# Build the execution-to-record path rewrite.
EXEC_PATH = re.compile("(" + "|".join(re.escape(root) for root in EXECUTION_ROOTS) + r")/([A-Za-z0-9_.-]+)") if EXECUTION_ROOTS else None
study_of = {}


def public(value):
    """Replace execution paths with sealed record paths in any string, list or dict."""
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [public(v) for v in value]
    if isinstance(value, str) and EXEC_PATH is not None:
        def record(match):
            name = match.group(2)
            if name not in study_of:
                attempt_json = Path(match.group(1)) / name / "attempt.json"
                study_of[name] = json.loads(attempt_json.read_text(encoding="utf-8")).get("study", STUDY) if attempt_json.is_file() else STUDY
            return str(RECORDS_ROOT / "runs" / study_of[name] / name / "attempt")
        return EXEC_PATH.sub(record, value)
    return value


def write_table(frame, name):
    """Write a pack table as CSV and parquet after the public-path rewrite."""
    frame = frame.copy()
    for column in tqdm(frame.columns, desc='g1_24_fault_pack_v2: Build the execution-to-record path rewr', leave=False):
        if frame[column].dtype == object:
            frame[column] = frame[column].map(lambda v: json.dumps(public(v), default=str) if isinstance(v, dict | list) else public(v))
    frame.to_csv(PACK / "tables" / f"{name}.csv", index=False)
    frame.to_parquet(PACK / "tables" / f"{name}.parquet", index=False)
    print(f"[G1-24 pack v2 table] {name} rows={len(frame)} columns={len(frame.columns)} path={(PACK / 'tables' / name).relative_to(OUTPUT_ROOT)}.csv", flush=True)
    return frame


print(f"[G1-24 pack v2 public paths] execution_roots={len(EXECUTION_ROOTS)} rewrite_target={RECORDS_ROOT / 'runs'}", flush=True)

# %% [markdown]
# ## 3. Stage Evidence
# Read each stage's own gates, observability and severity tables; nothing here is recomputed.

# %% [markdown]
# ### 3.1 Validation Gates
# A gate is one row of a stage's gates or verdict table, passing when its pass column is true or carries a declared pass value; summary verdicts are boolean or PASS fields of the stage's own run summary.

# %%
# Collect every gate row from every present stage.
sampler.set_phase("gates")


def summary_field(summary, dotted):
    """A dotted field of a run summary."""
    value = summary
    for part in dotted.split("."):
        value = value[part]
    return value


gate_rows = []
print(f"[G1-24 pack v2 gates] reading gates from {sum(len(s.get('gates', [])) for s in stage_map['stages'].values())} stage tables and {sum(len(s.get('summary_verdicts', [])) for s in stage_map['stages'].values())} summary verdicts", flush=True)
for stage, spec in tqdm(stage_map["stages"].items(), desc="Stage gates"):
    run = stages[stage]
    if not run["present"]:
        continue
    for gate in spec.get("gates", []):
        path = run["tables"] / gate["table"]
        table = pd.read_csv(path)
        digest = fp.sha256_file(path)
        if gate.get("pass_values"):
            passed = table[gate["column"]].astype(str).isin(gate["pass_values"])
        else:
            passed = table[gate["column"]].map(lambda v: str(v).strip().lower() == "true")
        names = table[gate["name"]].astype(str) if gate["name"] in table else pd.Series([f"row {i}" for i in range(len(table))])
        gating = table[gate["gating"]["column"]].isin(gate["gating"]["values"]) if gate.get("gating") else pd.Series(True, index=table.index)
        for index in range(len(table)):
            gate_rows.append({"stage": stage, "run_id": run["run_id"], "source": f"{gate['table']}#{index}", "gate": names.iloc[index], "gating": bool(gating.iloc[index]),
                              "pass": bool(passed.iloc[index]), "table_sha256": digest})
        (PACK / "gates" / f"{stage}__{gate['table']}").write_text(public(path.read_text(encoding="utf-8")), encoding="utf-8")
    for verdict in spec.get("summary_verdicts", []):
        if isinstance(verdict, dict):
            dotted = f"{verdict['field']} within {verdict['within']}"
            passed = abs(float(summary_field(run["summary"], verdict["field"]))) <= float(summary_field(run["summary"], verdict["within"]))
        else:
            value = summary_field(run["summary"], verdict)
            dotted, passed = verdict, value is True or str(value).upper() == "PASS"
        gate_rows.append({"stage": stage, "run_id": run["run_id"], "source": f"run_summary.json#{dotted}", "gate": dotted, "gating": True, "pass": passed, "table_sha256": fp.sha256_file(run["root"] / "outputs" / "run_summary.json")})
all_gates = write_table(pd.DataFrame(gate_rows), "validation_gates")
gates = all_gates[all_gates.gating]
gate_summary = gates.groupby("stage").agg(passed=("pass", "sum"), total=("pass", "size"), failed=("gate", lambda g: sorted(g[~gates.loc[g.index, "pass"]]))).reset_index()
gate_summary["reported_not_gating"] = gate_summary.stage.map(all_gates[~all_gates.gating].groupby("stage").size()).fillna(0).astype(int)
display(gate_summary)
for row in gate_summary.itertuples():
    print(f"[G1-24 pack v2 gates] stage={row.stage} passed={row.passed}/{row.total} reported_not_gating={row.reported_not_gating} failed={row.failed}", flush=True)

# %% [markdown]
# ### 3.2 Observability Per Channel
# Count, per family, stage and channel, the captures each scene recorded and how many its own measurement marked observable.

# %%
# Read each scene's channel observability table.
sampler.set_phase("observability")
obs_rows = []
print(f"[G1-24 pack v2 observability] families={len(stage_map['observability'])} reading each scene's own observable column", flush=True)
for family, sources in tqdm(stage_map["observability"].items(), desc="Observability"):
    for source in sources:
        run, spec = stages[source["stage"]], stage_map["stages"][source["stage"]]
        if not run["present"]:
            continue
        cols = spec["observability"]
        path = run["tables"] / cols["table"]
        table = pd.read_csv(path)
        if source.get("channels"):
            table = table[table[cols["channel"]].isin(source["channels"])]
        observable = table[cols["observable"]].map(lambda v: str(v).strip().lower() == "true")
        for channel, group in table.groupby(cols["channel"]):
            status = group[cols["status"]].astype(str).value_counts().to_dict() if cols.get("status") in group else {}
            obs_rows.append({"target": TARGET, "family": family, "stage": source["stage"], "run_id": run["run_id"], "channel": channel, "captures": len(group), "observable": int(observable.loc[group.index].sum()),
                             "status_counts": status, "observable_column": cols["observable"], "source": cols["table"], "table_sha256": fp.sha256_file(path)})
for stage, spec in stage_map["stages"].items():
    if spec.get("signatures") and stages[stage]["present"]:
        path = stages[stage]["tables"] / spec["signatures"]["table"]
        table = pd.read_csv(path)
        for family in spec["families"]:
            for row in table.itertuples(index=False):
                obs_rows.append({"target": TARGET, "family": family, "stage": stage, "run_id": stages[stage]["run_id"], "channel": getattr(row, spec["signatures"]["channel"]), "captures": 0, "observable": 0,
                                 "status_counts": {"signature_only": 1}, "observable_column": spec["signatures"]["signature"], "source": spec["signatures"]["table"], "table_sha256": fp.sha256_file(path), "signature": getattr(row, spec["signatures"]["signature"])})
observability = write_table(pd.DataFrame(obs_rows), "channel_observability")
display(observability[["family", "stage", "channel", "captures", "observable"]])

# %% [markdown]
# ### 3.3 Severity & Provenance
# Read every severity parameter from its stage table; each value becomes one provenance row naming the stage, run, table, row key, column and table hash.

# %%
# Read severity parameters with per-value provenance.
sampler.set_phase("severity")
prov_rows = []
print(f"[G1-24 pack v2 severity] families={len(stage_map['severity'])} parameters={sum(len(v) for v in stage_map['severity'].values())} plus registry severity for the temporal families", flush=True)
for family, parameters in tqdm(stage_map["severity"].items(), desc="Severity"):
    for parameter in parameters:
        run = stages[parameter["stage"]]
        if not run["present"]:
            continue
        path = run["tables"] / parameter["table"]
        table = pd.read_csv(path)
        for column, wanted in parameter.get("filter", {}).items():
            table = table[table[column] == wanted]
        digest = fp.sha256_file(path)
        for index, row in table.iterrows():
            key = {k: row[k] for k in parameter["key"]}
            prov_rows.append({"target": TARGET, "family": family, "parameter": parameter["parameter"], "value": float(row[parameter["column"]]), "unit": parameter["unit"], "band": key.get("band"),
                              "key": json.dumps(key, default=str), "stage": parameter["stage"], "run_id": run["run_id"], "table": parameter["table"], "row": int(index), "column": parameter["column"], "table_sha256": digest})


def numeric_leaves(node, path=(), unit=None, source=None):
    """Every numeric leaf of a registry severity block with its dotted path and the nearest unit and source above it."""
    if isinstance(node, dict):
        unit, source = node.get("unit", unit), node.get("source", source)
        for key, child in node.items():
            if key not in ("unit", "source"):
                yield from numeric_leaves(child, (*path, str(key)), unit, source)
    elif isinstance(node, list):
        for index, child in enumerate(node):
            yield from numeric_leaves(child, (*path, str(index)), unit, source)
    elif isinstance(node, int | float) and not isinstance(node, bool):
        yield ".".join(path), float(node), unit, source


registry_path = PACKAGE_ROOT / stage_map["registry"].format(target=TARGET)
registry_digest = fp.sha256_file(registry_path)
for family, entry in registries[TARGET]["families"]["temporal"].items():
    for dotted, value, unit, source in numeric_leaves(entry.get("severity", {})):
        prov_rows.append({"target": TARGET, "family": family, "parameter": f"{entry['severity_key']}.{dotted}", "value": value, "unit": unit or entry["severity_key"], "band": None, "key": json.dumps({"path": dotted}),
                          "stage": "registry", "run_id": "fault_registry_v3", "table": str(registry_path.relative_to(PACKAGE_ROOT)), "row": -1, "column": f"families.temporal.{family}.severity.{dotted}", "table_sha256": registry_digest, "cited_source": source})
provenance = write_table(pd.DataFrame(prov_rows), "parameter_provenance")
display(provenance.groupby(["family", "parameter", "unit"]).value.agg(["count", "min", "max"]).reset_index())

# %% [markdown]
# ## 4. Truth & Captures
# Index each scene's own truth records, damage masks and matched healthy and damaged captures, and measure masks and pair changes on the GPU.

# %% [markdown]
# ### 4.1 Truth Records
# Every scene ships its truth as JSON with a schema field; the pack indexes each record with its schema and hash.

# %%
# Index scene truth records.
sampler.set_phase("truth")
truth_rows = []
print("[G1-24 pack v2 truth] indexing truth JSON under each scene stage", flush=True)
for stage, spec in tqdm(stage_map["stages"].items(), desc="Truth"):
    run = stages[stage]
    if not run["present"] or not spec.get("scenes"):
        continue
    for path in sorted((run["root"] / "outputs" / spec["scenes"]).glob("*/truth/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        truth_rows.append({"stage": stage, "run_id": run["run_id"], "scene": path.parents[1].name, "file": path.name, "schema": record.get("schema", "absent") if isinstance(record, dict) else "list",
                           "not_applicable": json.dumps(record.get("not_applicable")) if isinstance(record, dict) else None, "sha256": fp.sha256_file(path)})
event_truth = write_table(pd.DataFrame(truth_rows), "event_truth")
display(event_truth.groupby(["stage", "schema"]).size().rename("records").reset_index())

# %% [markdown]
# ### 4.2 Damage Masks & Pairs
# Read capture files once on worker threads, hashing the bytes as they load, and reduce each mask and each healthy and damaged pair on the device. Test mode bounds the items per stage with `DT_FAULT_PACK_TEST_ITEMS`.

# %%
# Enumerate masks and pairs per scene stage.
sampler.set_phase("captures")
items = []
render_bytes = {}
print(f"[G1-24 pack v2 captures] enumerating masks and pairs, mode={RUN_MODE} items_per_stage={TEST_ITEMS if RUN_MODE == 'test' else 'all'}", flush=True)
for stage, spec in tqdm(stage_map["stages"].items(), desc="Capture enumeration"):
    run = stages[stage]
    if not run["present"] or not spec.get("renders"):
        continue
    root = fp.buffer_root(run, spec["renders"], RECORDS_ROOT, run["study"], BUFFER_RECORDS)
    files = sorted(p for p in root.rglob("*.npy"))
    render_bytes[stage] = sum(p.stat().st_size for p in files)
    masks = [p for p in files if p.name.endswith("damage_mask.npy")]
    prefixes = tuple(f"{prefix}__" for prefix in spec.get("damaged_prefixes", ["damaged"]))
    pairs = [(p.with_name("healthy__" + p.name.split("__", 1)[1]), p) for p in files if p.name.startswith(prefixes) and p.name.endswith("__rgb.npy")]
    pairs = [(h, d) for h, d in pairs if h.is_file()]
    if RUN_MODE == "test":
        masks, pairs = masks[:TEST_ITEMS], pairs[:TEST_ITEMS]
    items += [{"stage": stage, "kind": "mask", "paths": (m,), "root": root} for m in masks] + [{"stage": stage, "kind": "pair", "paths": pair, "root": root} for pair in pairs]
    print(f"[G1-24 pack v2 captures] stage={stage} buffers={root} npy_files={len(files)} bytes={render_bytes[stage]} masks={len(masks)} pairs={len(pairs)}", flush=True)


def load(item):
    """Read the item's files once, returning arrays, hashes and bytes read."""
    arrays, digests, nbytes = [], [], 0
    for path in item["paths"]:
        raw = path.read_bytes()
        nbytes += len(raw)
        digests.append(hashlib.sha256(raw).hexdigest())
        arrays.append(np.load(io.BytesIO(raw), allow_pickle=False))
    return item, arrays, digests, nbytes


# %%
# Reduce masks and pairs on the device while the next files load.
mask_rows, pair_rows, read_bytes = [], [], 0
capture_started = time.perf_counter()
with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
    for item, arrays, digests, nbytes in tqdm(pool.map(load, items), total=len(items), desc="Captures"):
        read_bytes += nbytes
        rel = [str(p.relative_to(item["root"])) for p in item["paths"]]
        record_root = str(item["root"]) if str(item["root"]).startswith(str(RECORDS_ROOT)) else str(RECORDS_ROOT / "runs" / stages[item["stage"]]["study"] / stages[item["stage"]]["run_id"] / "attempt" / "outputs" / stage_map["stages"][item["stage"]]["renders"])
        if item["kind"] == "mask":
            mask = cp.asarray(arrays[0]) > 0
            mask = mask.any(axis=-1) if mask.ndim == 3 else mask
            pixels = int(mask.sum())
            ys, xs = cp.nonzero(mask) if pixels else (None, None)
            mask_rows.append({"stage": item["stage"], "mask": rel[0], "record_root": record_root, "shape": json.dumps(list(arrays[0].shape)), "pixels": pixels,
                              "bbox": json.dumps([int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())]) if pixels else None, "sha256": digests[0]})
        else:
            healthy, damaged = (cp.asarray(a).astype(cp.float32) for a in arrays)
            delta = cp.abs(damaged - healthy)
            per_pixel = delta.max(axis=-1) if delta.ndim == 3 else delta
            pair_rows.append({"stage": item["stage"], "healthy": rel[0], "damaged": rel[1], "record_root": record_root, "dtype": str(arrays[0].dtype), "shape": json.dumps(list(arrays[0].shape)),
                              "changed_pixels": int((per_pixel > PAIR_CHANGE_THRESHOLD).sum()), "mean_abs_change": float(delta.mean()), "max_abs_change": float(delta.max()), "healthy_sha256": digests[0], "damaged_sha256": digests[1]})
cp.cuda.Stream.null.synchronize()
capture_s = time.perf_counter() - capture_started
if not mask_rows or not pair_rows:
    raise RuntimeError(f"the pack found {len(mask_rows)} masks and {len(pair_rows)} pairs over {len(items)} items; every scene stage's buffers must be readable, see the per-stage counts above")
if RELEASE_LABELS:
    verdict_path = Path(RELEASE_LABELS) / "repeat_verdicts.csv"
    if not str(verdict_path).startswith(PUBLISHED_ROOTS) or not verdict_path.is_file():
        raise FileNotFoundError(f"DT_FAULT_PACK_RELEASE_LABELS must name a published release labels folder holding repeat_verdicts.csv, got {verdict_path}")
    verdict_rows = pd.read_csv(verdict_path).to_dict("records")
    mask_rows = fp.repeat_marks(mask_rows, {s: r["run_id"] for s, r in stages.items() if r["present"]}, verdict_rows)
    marked = [m for m in mask_rows if m["repeat_base_status"] is not None]
    variants = [m for m in marked if m["repeat_status"] is None]
    print(f"[G1-24 pack v2 repeats] release={verdict_path} verdicts={len(verdict_rows)} masks_marked={len(marked)} render_masks={len(marked) - len(variants)} exposure_variants={len(variants)} "
          f"marginal={sum(m['marginal'] for m in marked)} image_only_eligible={sum(m['image_only_eligible'] for m in mask_rows)}/{len(mask_rows)}", flush=True)
masks_table = write_table(pd.DataFrame(mask_rows), "spatial_masks")
pairs_table = write_table(pd.DataFrame(pair_rows), "pairs")
print(f"[G1-24 pack v2 captures] items={len(items)} bytes_read={read_bytes} seconds={capture_s:.1f} mib_per_s={read_bytes / 2**20 / max(capture_s, 1e-9):.1f} change_threshold={PAIR_CHANGE_THRESHOLD} peak_device_mib={cp.get_default_memory_pool().total_bytes() / 2**20:.0f}", flush=True)
display(pairs_table.groupby("stage").agg(pairs=("damaged", "size"), changed_pairs=("changed_pixels", lambda v: int((v > 0).sum()))).reset_index())

# %% [markdown]
# ## 5. Family Table
# One row per family: the assembled JWST families, the not-applicable and no-run families, the pending combined scene, the stopped lanes and the Roman rows the cap leaves unrendered.

# %% [markdown]
# ### 5.1 Named Gaps
# A gap is named from an artifact: the registry basis, a stage's own gaps table, a test-mode or unsealed stage, a failing gate, a pending stage or a scene withheld for private paths.

# %%
# Gather named gaps per family from their stages and the registry basis.
sampler.set_phase("families")
stage_families = {}
for stage, spec in stage_map["stages"].items():
    for family in spec["families"]:
        stage_families.setdefault(family, []).append(stage)
basis_families = {**basis["visual"]}
stage_gaps = {}
print(f"[G1-24 pack v2 gaps] reading named gaps for {len(stage_map['stages'])} stages", flush=True)
for stage, spec in tqdm(stage_map["stages"].items(), desc="Stage gaps"):
    run = stages[stage]
    gaps = []
    if not run["present"]:
        gaps.append(f"{stage}: pending, {run['pending']}")
    else:
        if run["run_mode"] != "full":
            gaps.append(f"{stage}: run {run['run_id']} executed in {run['run_mode']} mode, not a full-mode run of record")
        if not run["sealed"]:
            gaps.append(f"{stage}: run {run['run_id']} is unsealed")
        failed = gates[(gates.stage == stage) & (~gates["pass"])]
        if len(failed):
            gaps.append(f"{stage}: {len(failed)} gate(s) failed in its own tables: {sorted(failed.gate)}")
        if spec.get("gaps_table") and (run["tables"] / spec["gaps_table"]).is_file():
            gaps += [f"{stage}: {row.item}: {row.finding}" for row in pd.read_csv(run["tables"] / spec["gaps_table"]).itertuples()]
        private = run["summary"].get("private_path_files")
        if private:
            gaps.append(f"{stage}: {len(private)} scene(s) carry private paths in their own files ({sorted(private)}) and are withheld from the pack until fixed at the source")
    stage_gaps[stage] = gaps
print(f"[G1-24 pack v2 gaps] per stage: {({s: len(g) for s, g in stage_gaps.items()})}", flush=True)

# %% [markdown]
# ### 5.2 Family Rows
# Assemble each family's row from its severity provenance, gates, observability, approvals and gaps; a family is not applicable when a stage records its host as unsourced on the target.

# %%
# Build the family rows for the assembled target.
family_rows = []
print(f"[G1-24 pack v2 families] building rows for target={TARGET}, stopped lanes and unrendered targets {list(stage_map['not_rendered_targets'])}", flush=True)
for kind, families in (("target_damage", registries[TARGET]["families"]["visual"]), ("inspector_fault", registries[TARGET]["families"]["temporal"]), ("combined", {"combined_scene": {"family_class": "combined_scene"}})):
    for family, entry in tqdm(families.items(), desc=f"{kind} rows"):
        own = stage_families.get(family, [])
        sev = provenance[provenance.family == family]
        bands = sorted(b for b in sev.band.dropna().unique())
        gaps = [g for s in own for g in stage_gaps[s]]
        if family in basis_families and basis_families[family].get("severity_gap"):
            gaps.insert(0, f"registry basis: {basis_families[family]['severity_gap']}")
        recurrence_gap = None
        if not bands:
            if family in stage_map["recurrence_gaps"]:
                recurrence_gap = quote(stage_map["recurrence_gaps"][family]["decision"])
            elif family in basis_families and basis_families[family].get("severity_gap"):
                recurrence_gap = f"registry basis: {basis_families[family]['severity_gap']}"
            elif kind == "inspector_fault":
                recurrence_gap = f"registry severity key {entry.get('severity_key')} is a specified bound, not a recurrence band"
            else:
                recurrence_gap = "no stage table keys this family's severity by recurrence band"
        status, reason = "assembled", None
        rule = stage_map["not_applicable"].get(family)
        if rule and stages[rule["stage"]]["present"]:
            table = pd.read_csv(stages[rule["stage"]]["tables"] / rule["table"])
            hit = table[table[rule["match_column"]] == rule["match"]]
            if len(hit):
                status, reason = "not_applicable", f"{rule['stage']} {rule['table']}: " + "; ".join(str(hit.iloc[0][column]) for column in rule["reason_columns"])
                if entry.get("applicable") is True:
                    gaps.append(f"registry v3 marks {family} applicable on {TARGET} while {rule['stage']} records its host construction as unsourced; the registry is regenerated once the basis carries the stage finding")
        if status == "assembled" and not own:
            status, reason = "no_run", basis_families.get(family, {}).get("severity_gap", "no stage in the stage map answers this family")
        if status == "assembled" and own and not any(stages[s]["present"] for s in own):
            status, reason = "pending", "; ".join(stages[s]["pending"] for s in own)
        if kind == "inspector_fault" and not len(observability[observability.family == family]):
            gaps.append(f"no input stage measures per-channel observability for {family}; injection {entry.get('injection', {}).get('status', 'unrecorded')}: {entry.get('injection', {}).get('reason', 'unrecorded')}")
        fam_gates = gates[gates.stage.isin(own)]
        fam_obs = observability[observability.family == family]
        family_rows.append({
            "target": TARGET, "family": family, "kind": kind, "family_class": entry.get("family_class"), "status": status, "reason": public(reason),
            "severity_basis": (entry.get("severity") or {}).get("basis") if kind == "target_damage" else entry.get("severity_key"),
            "severity": {p: {"unit": g.unit.iloc[0], "min": float(g.value.min()), "max": float(g.value.max()), "values": len(g)} for p, g in sev.groupby("parameter")},
            "recurrence_bands": bands, "recurrence_years": [b["recurrence_years"] for b in (entry.get("severity") or {}).get("bands", []) if b["id"] in bands] if kind == "target_damage" else [],
            "recurrence_gap": recurrence_gap, "provenance_rows": len(sev),
            "gates_passed": int(fam_gates["pass"].sum()), "gates_total": len(fam_gates), "gates_failed": sorted(fam_gates.gate[~fam_gates["pass"]]),
            "approval": [{"decision": a["decision"], "state": a["state"], "quote": quote(a["decision"])} for a in stage_map["approvals"].get(family, [])]
            or ([{"decision": None, "state": f"injection {entry['injection'].get('status')}", "quote": f"registry v3 families.temporal.{family}.injection: {entry['injection'].get('reason')}"}] if entry.get("injection") else []),
            "observability": {f"{r.stage}:{r.channel}": f"{r.observable}/{r.captures}" if r.captures else "signature_only" for r in fam_obs.itertuples()},
            "stages": [stages[s]["run_id"] if stages[s]["present"] else f"{s} (pending)" for s in own], "sealed": all(stages[s].get("sealed", False) for s in own) if own else False,
            "named_gaps": gaps, "decisions": entry.get("decisions", []),
        })
for lane in stage_map["stopped_lanes"]:
    family_rows.append({"target": TARGET, "family": lane["family"], "kind": "stopped_lane", "family_class": lane["lane"], "status": "stopped", "reason": " | ".join(quote(d) for d in lane["decisions"]),
                        "severity": {}, "recurrence_bands": [], "recurrence_years": [], "provenance_rows": 0, "gates_passed": 0, "gates_total": 0, "gates_failed": [], "approval": [], "observability": {},
                        "stages": [], "sealed": False, "named_gaps": [f"lane {lane['lane']} stopped; partial results stay in their attempts as evidence"], "decisions": lane["decisions"]})
for target, decision in stage_map["not_rendered_targets"].items():
    for kind, families in (("target_damage", registries[target]["families"]["visual"]), ("inspector_fault", registries[target]["families"]["temporal"])):
        for family, entry in families.items():
            family_rows.append({"target": target, "family": family, "kind": kind, "family_class": entry.get("family_class"), "status": "not_applicable", "reason": quote(decision),
                                "severity": {}, "recurrence_bands": [], "recurrence_years": [], "provenance_rows": 0, "gates_passed": 0, "gates_total": 0, "gates_failed": [], "approval": [], "observability": {},
                                "stages": [], "sealed": False, "named_gaps": [f"{target} registry v3 status {registries[target]['status']}; damage profile and rebuild recipe only in this window"], "decisions": [decision]})
families_table = pd.DataFrame(family_rows)
write_table(families_table, "fault_families")
display(families_table[["target", "family", "kind", "status", "recurrence_bands", "provenance_rows", "gates_passed", "gates_total"]])
for row in families_table[families_table.target == TARGET].itertuples():
    print(f"[G1-24 pack v2 family] {row.family} kind={row.kind} status={row.status} bands={row.recurrence_bands} provenance={row.provenance_rows} gates={row.gates_passed}/{row.gates_total} gaps={len(row.named_gaps)}", flush=True)

# %% [markdown]
# ### 5.3 Plausibility Report
# Summarise, per family, whether its severity, gates and observability are all read from stage artifacts and which conflicts the pack found between the registry and the stages.

# %%
# Write the plausibility report.
print(f"[G1-24 pack v2 plausibility] summarising {len(families_table)} family rows", flush=True)
assembled = families_table[(families_table.target == TARGET) & (families_table.kind != "stopped_lane")]
plausibility = {"schema": "g1_24_plausibility_v2", "task_card": "G1-24", "cap_decision": quote(stage_map["cap_decision"]), "run_mode": RUN_MODE,
                "families": {r.family: {"status": r.status, "severity_from_artifacts": r.provenance_rows > 0, "gates": f"{r.gates_passed}/{r.gates_total}", "observable_channels": sorted(k for k, v in r.observability.items() if v not in ("signature_only",) and not v.startswith("0/")),
                                        "gaps": len(r.named_gaps)} for r in assembled.itertuples()},
                "registry_conflicts": [g for r in assembled.itertuples() for g in r.named_gaps if g.startswith("registry v3 marks")],
                "stages_test_mode": sorted(s for s, r in stages.items() if r["present"] and r["run_mode"] != "full"), "stages_pending": sorted(s for s, r in stages.items() if not r["present"])}
fp.write_json_atomic(PACK / "plausibility_report.json", public(plausibility))
print(f"[G1-24 pack v2 plausibility] families={len(plausibility['families'])} conflicts={len(plausibility['registry_conflicts'])} test_mode_stages={plausibility['stages_test_mode']} pending={plausibility['stages_pending']}", flush=True)

# %% [markdown]
# ## 6. Benchmark & Media
# Show observable captures against captures per family and channel, and carry each stage's own figures with their sidecars.

# %% [markdown]
# ### 6.1 Observability Benchmark
# The benchmark a consumer samples against is the observable fraction per family and channel on the assembled target; the unrendered target carries its not-applicable reason.

# %%
# Draw the observability benchmark.
print(f"[G1-24 pack v2 benchmark] observable fraction per family and channel from {len(observability)} observability rows", flush=True)
sampler.set_phase("media")
bench = observability[observability.captures > 0].groupby(["family", "channel"]).agg(captures=("captures", "sum"), observable=("observable", "sum")).reset_index()
bench["observable_fraction"] = bench.observable / bench.captures
bench_table = write_table(bench, "benchmark_observability")
grid = bench.pivot(index="family", columns="channel", values="observable_fraction")
figure, axis = plt.subplots(figsize=(1.2 * max(len(grid.columns), 4) + 3, 0.6 * max(len(grid), 3) + 2))
image = axis.imshow(grid.to_numpy(dtype=float), vmin=0, vmax=1, cmap="viridis", aspect="auto")
axis.set_xticks(range(len(grid.columns)), grid.columns, rotation=45, ha="right")
axis.set_yticks(range(len(grid.index)), grid.index)
for (i, j), value in np.ndenumerate(grid.to_numpy(dtype=float)):
    if not np.isnan(value):
        axis.text(j, i, f"{int(bench.set_index(['family', 'channel']).loc[(grid.index[i], grid.columns[j]), 'observable'])}/{int(bench.set_index(['family', 'channel']).loc[(grid.index[i], grid.columns[j]), 'captures'])}", ha="center", va="center", color="white", fontsize=8)
figure.colorbar(image, ax=axis, label="observable fraction")
axis.set_title(f"{TARGET} observable captures per family and channel")
figure.tight_layout()
figure.savefig(MEDIA_ROOT / "benchmark_observability.png", dpi=120)
fp.write_json_atomic(MEDIA_ROOT / "benchmark_observability.sidecar.json", public(bench.to_dict(orient="records")))
plt.show()
print(f"[G1-24 pack v2 benchmark] cells={len(bench)} families={bench.family.nunique()} channels={bench.channel.nunique()} figure={(MEDIA_ROOT / 'benchmark_observability.png').relative_to(OUTPUT_ROOT)}", flush=True)

# %% [markdown]
# ### 6.2 Stage Figures
# Copy every stage figure that ships with its own sidecar, so each image in the pack keeps the numbers it shows.

# %%
# Copy stage figures with sidecars into the pack media.
media_rows = []
print("[G1-24 pack v2 media] copying stage figures that carry their own sidecar", flush=True)
for stage, run in tqdm(stages.items(), desc="Stage figures"):
    if not run["present"]:
        continue
    for image_path in sorted((run["root"] / "outputs" / "figures").glob("*.png")):
        sidecar = image_path.with_suffix(".sidecar.json")
        if sidecar.is_file():
            target_dir = MEDIA_ROOT / stage
            target_dir.mkdir(exist_ok=True)
            shutil.copy2(image_path, target_dir / image_path.name)
            fp.write_json_atomic(target_dir / sidecar.name, public(json.loads(sidecar.read_text(encoding="utf-8"))))
            media_rows.append({"stage": stage, "figure": image_path.name, "sha256": fp.sha256_file(image_path)})
media = write_table(pd.DataFrame(media_rows, columns=["stage", "figure", "sha256"]), "media_index")
print(f"[G1-24 pack v2 media] figures={len(media)} per_stage={media.groupby('stage').size().to_dict()}", flush=True)
display(media.groupby("stage").size().rename("figures").reset_index())

# %% [markdown]
# ## 7. Publication Staging & Compute
# Copy the scenes that are free of private paths, scan the pack, write the manifest, the reproduction record and the full-mode wall estimate, then plot the compute the assembly used.

# %% [markdown]
# ### 7.1 Scenes, Private Paths, Manifest & Reproduction Record
# A scene whose own files name a private path is withheld and named as a gap; the scan runs over everything else before the manifest is written.

# %%
# Copy clean scenes, scan for private paths and write the manifest and REPRODUCE.json.
sampler.set_phase("staging")
withheld = []
print(f"[G1-24 pack v2 staging] copy_scenes={COPY_SCENES}; scanning each scene for private paths before it is copied", flush=True)
for stage, spec in tqdm(stage_map["stages"].items(), desc="Scenes"):
    run = stages[stage]
    if not (COPY_SCENES and run["present"] and spec.get("scenes")):
        continue
    for scene in sorted(p for p in (run["root"] / "outputs" / spec["scenes"]).iterdir() if p.is_dir()):
        mentions = publication.private_mentions(scene, max_bytes=PUBLICATION_TEXT_MAX_BYTES)
        if mentions:
            withheld.append({"stage": stage, "scene": scene.name, "files": sorted({m["path"] for m in mentions})})
            continue
        shutil.copytree(scene, PACK / "scenes" / stage / scene.name, dirs_exist_ok=True)
fp.write_json_atomic(PACK / "withheld_scenes.json", withheld)
offenders = publication.private_mentions(PACK, max_bytes=PUBLICATION_TEXT_MAX_BYTES)
print(f"[G1-24 pack v2 private-path scan] scenes_withheld={len(withheld)} findings={len(offenders)}", flush=True)
if offenders:
    raise RuntimeError(f"{len(offenders)} private path mentions in the pack, first: {offenders[:5]}")
head = subprocess.run(["git", "-C", str(PACKAGE_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
manifest = [{"path": str(p.relative_to(PACK)), "bytes": p.stat().st_size, "sha256": fp.sha256_file(p)} for p in tqdm(sorted(q for q in PACK.rglob("*") if q.is_file()), desc="Manifest")]
registry_inputs = [registries[t]["target_stage"] for t in registries] + ([str(Path(RELEASE_LABELS) / "repeat_verdicts.csv")] if RELEASE_LABELS else [])
reproduce = dict(  # noqa: C408 - the clean-clone recipe travels as the entry_point keyword the shape gate recognises
    schema="jwst-asset-reproduce-v1", repository=os.environ.get("DT_CANONICAL_REPOSITORY", "jwst-inspect/jwst_inspect"), commit=head,
    entry_point=f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {head} && sbatch sbatch/run_g1_24_fault_pack_v2.sbatch with DT_FAULT_PACK_STAGE_ATTEMPTS naming the sealed stage records listed under runs and the measured GPU plan",
    environment="kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit",
    run_record=str(RECORDS_ROOT / "runs" / STUDY / ATTEMPT_ROOT.name),
    inputs=[{"path": p, "sha256": fp.sha256_file(Path(p))} for p in registry_inputs if p.startswith(PUBLISHED_ROOTS) and Path(p).is_file()],
    runs=[{"stage": s, "run_id": r["run_id"], "sealed_record": r["sealed_record"], "sealed_when_packed": r["sealed"], "run_mode": r["run_mode"], "commit": r["commit"]} for s, r in stages.items() if r["present"]],
    pending=[{"stage": s, "experiment": r["experiment"], "reason": r["pending"]} for s, r in stages.items() if not r["present"]],
)
fp.write_json_atomic(PACK / "REPRODUCE.json", public(reproduce))
pd.DataFrame(manifest).to_csv(PACK / "PACK_MANIFEST.csv", index=False)
print(f"[G1-24 pack v2 staging] files={len(manifest)} bytes={sum(r['bytes'] for r in manifest)} commit={head[:12]} runs={len(reproduce['runs'])} pending={len(reproduce['pending'])} unsealed={sum(not r['sealed_when_packed'] for r in reproduce['runs'])}", flush=True)
print(f"[G1-24 pack v2 request] jwst-asset-publish scan {PACK.relative_to(OUTPUT_ROOT)}; request --group digital_twin --deliverable {DELIVERABLE} --version {VERSION} once the full run is sealed", flush=True)

# %% [markdown]
# ### 7.2 Full-Mode Wall Estimate
# Extrapolate the full run from this run's own capture throughput: every render byte of every scene stage is read once, at the measured rate, on top of the time the rest of the assembly took.

# %%
# Estimate the full-mode wall time from this run's measured rates.
print(f"[G1-24 pack v2 wall estimate] extrapolating from {read_bytes} capture bytes read in {capture_s:.1f} s", flush=True)
elapsed_s = time.perf_counter() - started
full_bytes = sum(render_bytes.values())
rate = read_bytes / max(capture_s, 1e-9)
estimate = {"run_mode": RUN_MODE, "elapsed_s": round(elapsed_s, 1), "capture_s": round(capture_s, 1), "capture_bytes_read": read_bytes, "capture_mib_per_s": round(rate / 2**20, 1),
            "render_bytes_all_stages": full_bytes, "non_capture_s": round(elapsed_s - capture_s, 1), "full_capture_s_estimate": round(full_bytes / max(rate, 1.0), 1),
            "full_wall_s_estimate": round(elapsed_s - capture_s + full_bytes / max(rate, 1.0), 1), "basis": "full mode reads every npy under each scene stage's renders once; pairs and masks are a subset, so this bounds the capture phase from above"}
fp.write_json_atomic(OUTPUT_ROOT / "wall_estimate.json", estimate)
print(f"[G1-24 pack v2 wall estimate] {estimate}", flush=True)

# %% [markdown]
# ### 7.3 Compute Usage
# Plot CPU, memory, device utilization, device memory, disk and network over the assembly, shaded by phase, and print the run summary.

# %%
# Stop the sampler, draw the compute figure and print the run summary.
print("[G1-24 pack v2 compute] stopping the sampler and drawing the compute figure", flush=True)
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
series = (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB"))
for axis, (column, label) in zip(axes, series, strict=True):
    axis.plot(compute.minutes, compute[column], color="#76b900")
    axis.set_ylabel(label)
    for name, group in compute.groupby("phase", sort=False):
        axis.axvspan(group.minutes.min(), group.minutes.max(), alpha=0.08, color="#3a3a3a")
        if column == "cpu_pct":
            axis.text(group.minutes.min(), axis.get_ylim()[1] * 0.9, name, fontsize=7)
axes[-1].set_xlabel("minutes")
figure.tight_layout()
figure.savefig(FIGURE_ROOT / "compute_usage.png", dpi=110)
fp.write_json_atomic(FIGURE_ROOT / "compute_usage.sidecar.json", compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_mib_max=("gpu_mem_mib", "max")).reset_index().to_dict(orient="records"))
plt.show()
run_summary = {"run_mode": RUN_MODE, "pack": str(PACK.relative_to(ATTEMPT_ROOT)), "files": len(manifest), "bytes": sum(r["bytes"] for r in manifest), "families": len(families_table), "status_counts": families_table.status.value_counts().to_dict(),
               "provenance_rows": len(provenance), "gates": f"{int(gates['pass'].sum())}/{len(gates)}", "masks": len(masks_table), "pairs": len(pairs_table), "scenes_withheld": len(withheld),
               "full_wall_s_estimate": estimate["full_wall_s_estimate"], "elapsed_s": round(time.perf_counter() - started, 1), "attempt": ATTEMPT_ROOT.name, "commit": head}
fp.write_json_atomic(OUTPUT_ROOT / "run_summary.json", run_summary)
print(f"[g1_24_fault_pack_v2 done] {run_summary}", flush=True)
