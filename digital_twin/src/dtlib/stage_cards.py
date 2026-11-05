"""Read the fault pack v2 pipeline and its stage cards, resolve each card's runs to their attempts, and verify the linked artifacts without rerunning any stage."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from dtlib import damage_sources as ds
from dtlib import scratch

PIPELINE_SCHEMA = "fault-pack-v2-pipeline-v1"
CARD_SCHEMA = "fault-pack-v2-stage-card-v1"
CARD_KEYS = ("schema", "stage", "task_card", "owner", "checkpoint", "notebook", "entry_point", "target_knob", "approval", "runs")
RUN_KEYS = ("attempt", "role")
# approval.state of a card; the lane's finer wording, when it has one, rides in approval.detail
APPROVAL_STATES = ("approved", "held", "test_only", "pending", "not_applicable", "stopped")
GATES_DEFAULT = "outputs/tables/gates.csv"
SUMMARY_DEFAULT = "outputs/run_summary.json"
# a card or run may override any key: the cost table, the wall-second columns summed, and the columns naming one launch when a launch's wall time repeats on each of its rows
COST_DEFAULT = {"file": "outputs/tables/gpu_cost.csv", "columns": ["elapsed_s"], "per": None}
JOB_LOG = re.compile(r"(?:^slurm-|_)(\d+)\.(?:out|log)$")
DECISION_LINE = re.compile(r"^- (\d{4}-\d{2}-\d{2}) (D-[a-z0-9]+-\d+) (.*)$")


def executions_root() -> Path:
    """Attempt root directory the allocator writes to, from the same knobs and default."""
    return scratch.executions_root()


def load_pipeline(path: Path) -> dict:
    """Pipeline record with its stages checked for unique ids, known upstream stages and no cycle."""
    pipe = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if pipe.get("schema") != PIPELINE_SCHEMA:
        raise ValueError(f"{path}: schema {pipe.get('schema')!r}, expected {PIPELINE_SCHEMA}")
    ids = [s["id"] for s in pipe["stages"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate stage ids {sorted({i for i in ids if ids.count(i) > 1})}")
    unknown = {(s["id"], u) for s in pipe["stages"] for u in s["upstream"] if u not in ids}
    if unknown:
        raise ValueError(f"{path}: upstream stages not in the pipeline {sorted(unknown)}")
    pipe["order"] = topological(pipe["stages"])
    return pipe


def topological(stages: list[dict]) -> list[str]:
    """Stage ids in dependency order, keeping the listed order among independent stages."""
    done, order = set(), []
    pending = [s["id"] for s in stages]
    upstream = {s["id"]: set(s["upstream"]) for s in stages}
    while pending:
        ready = [i for i in pending if upstream[i] <= done]
        if not ready:
            raise ValueError(f"dependency cycle among {pending}")
        order.append(ready[0])
        done.add(ready[0])
        pending.remove(ready[0])
    return order


def depth(stages: list[dict]) -> dict[str, int]:
    """Longest upstream chain length of each stage, the column it is drawn in."""
    upstream = {s["id"]: s["upstream"] for s in stages}
    memo: dict[str, int] = {}

    def walk(i):
        if i not in memo:
            memo[i] = 1 + max((walk(u) for u in upstream[i]), default=-1)
        return memo[i]

    return {i: walk(i) for i in upstream}


def load_cards(folder: Path, pipeline: dict) -> dict[str, dict]:
    """Stage cards found in a folder, each checked for its schema, required keys, a pipeline stage and complete run entries."""
    ids = {s["id"] for s in pipeline["stages"]}
    cards = {}
    for path in sorted(Path(folder).glob("*.yaml")):
        card = yaml.safe_load(path.read_text(encoding="utf-8"))
        missing = [k for k in CARD_KEYS if k not in card]
        if card.get("schema") != CARD_SCHEMA or missing:
            raise ValueError(f"{path}: schema {card.get('schema')!r} (expected {CARD_SCHEMA}), missing keys {missing}")
        if card["stage"] not in ids or path.stem != card["stage"]:
            raise ValueError(f"{path}: stage {card['stage']!r} must be a pipeline stage and match the file name")
        approval = card["approval"] or {}
        if approval.get("state") not in APPROVAL_STATES or not isinstance(approval.get("decisions"), list):
            raise ValueError(f"{path}: approval.state {approval.get('state')!r} must be one of {APPROVAL_STATES} with an approval.decisions list")
        for target, runs in card["runs"].items():
            for run in runs:
                absent = [k for k in RUN_KEYS if k not in run]
                if absent:
                    raise ValueError(f"{path}: a {target} run lacks {absent}")
        card["card_path"] = str(path)
        card["card_sha256"] = ds.sha256_file(path)
        cards[card["stage"]] = card
    return cards


def run_root(run: dict, root: Path | None = None) -> Path:
    """Directory holding a run: its sealed record when one is named, otherwise its attempt under the given root, or under whichever scratch area holds it when the root is the default."""
    if run.get("sealed_record"):
        return Path(run["sealed_record"])
    roots = scratch.executions_roots() if root is None or Path(root) == executions_root() else (Path(root),)
    return scratch.find_attempt(run["attempt"], roots)


def read_gates(root: Path, rel: str = GATES_DEFAULT) -> dict:
    """Gates passed, total and the names of the failing gates from a stage's own gates table."""
    path = root / rel
    if not path.is_file():
        return {"gates_path": str(path), "gates_found": False, "passed": None, "total": None, "failing": []}
    gates = pd.read_csv(path)
    ok = gates["pass"].astype(str).str.lower().isin(["true", "1"])
    return {"gates_path": str(path), "gates_found": True, "passed": int(ok.sum()), "total": int(len(gates)), "failing": gates.loc[~ok, "gate"].astype(str).tolist()}


def read_value(root: Path, entry: dict):
    """One headline value read from a run artifact: a JSON key path, or a CSV column at the row a filter selects."""
    path = root / entry["file"]
    if entry["file"].endswith(".json"):
        value = json.loads(path.read_text())
        for key in entry["key"].split("."):
            value = value[key]
        return value
    table = pd.read_csv(path, float_precision="round_trip")
    for column, wanted in entry.get("where", {}).items():
        table = table[table[column].astype(str) == str(wanted)]
    if len(table) != 1:
        raise ValueError(f"{path}: filter {entry.get('where')} selects {len(table)} rows, expected 1")
    return table[entry["column"]].iloc[0]


def run_jobs(root: Path, run: dict) -> list[str]:
    """Scheduler job ids of a run: named on its card entry, else in its run summaries, else in the names of the logs its jobs wrote."""
    if run.get("job"):
        return [str(j) for j in (run["job"] if isinstance(run["job"], list) else [run["job"]])]
    for summary in [root / SUMMARY_DEFAULT, *sorted(root.glob("outputs/runs/*/reports/run_summary.json"))]:
        if summary.is_file():
            record = json.loads(summary.read_text())
            job = record.get("job") or record.get("slurm_job_id")
            if job:
                return [str(job)]
    return sorted({m.group(1) for p in (root / "logs").glob("*") if (m := JOB_LOG.search(p.name))}, key=int)


def sacct_elapsed(jobs: list[str]) -> tuple[float | None, list[str]]:
    """Elapsed wall seconds the scheduler accounts for the given jobs, summed, and the job ids it found."""
    out = subprocess.run(["sacct", "-j", ",".join(jobs), "-X", "-n", "-P", "-o", "JobID,ElapsedRaw"], capture_output=True, text=True, check=True).stdout
    rows = [line.split("|") for line in out.splitlines() if line.strip()]
    return (sum(float(r[1]) for r in rows) if rows else None), [r[0] for r in rows]


def run_cost(root: Path, run: dict, card_cost: dict | None = None) -> dict:
    """Wall seconds of one run and their source: the named cost columns of its cost table, else the scheduler's elapsed time for its jobs."""
    spec = {**COST_DEFAULT, **(card_cost or {}), **(run.get("cost") or {})}
    path = root / spec["file"]
    note = f"no {spec['file']}"
    if path.is_file():
        table = pd.read_csv(path)
        absent = [c for c in spec["columns"] if c not in table]
        if not absent:
            if spec["per"]:
                table = table.drop_duplicates(spec["per"])
            return {"wall_s": float(table[spec["columns"]].to_numpy().sum()), "source": f"cost table {'+'.join(spec['columns'])}" + (f" per {'+'.join(spec['per'])}" if spec["per"] else ""),
                    "rows": int(len(table)), "jobs": "", "cost_note": ""}
        note = f"{spec['file']} lacks {absent}"
    jobs = run_jobs(root, run)
    if jobs:
        elapsed, found = sacct_elapsed(jobs)
        if found:
            return {"wall_s": elapsed, "source": "sacct elapsed", "rows": None, "jobs": ",".join(found), "cost_note": note}
        note += f"; sacct found none of jobs {jobs}"
    else:
        note += "; no job id recorded"
    return {"wall_s": None, "source": "none", "rows": None, "jobs": "", "cost_note": note}


def seal_manifest(root: Path) -> dict[str, dict]:
    """Rows of the seal manifest beside a sealed record's attempt or directory folder, keyed by path relative to that folder; empty when the root is not sealed."""
    manifest = Path(root).parent / "manifest.csv"
    if Path(root).name not in ("attempt", "directory") or not manifest.is_file():
        return {}
    rows = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    prefix = f"{Path(root).name}/"
    return {r["path"][len(prefix):]: r for r in rows.to_dict("records") if r["path"].startswith(prefix)}


def verify_digests(root: Path, digests: dict[str, str]) -> list[dict]:
    """Recorded sha256 of each named artifact against its file now, one row per artifact; in a sealed record a file whose private paths the seal rewrote matches through the manifest's source digest, and only while it still hashes to the manifest's sealed digest."""
    sealed = seal_manifest(root)
    rows = []
    for rel, recorded in digests.items():
        path = root / rel
        found = ds.sha256_file(path) if path.is_file() else None
        row = {"artifact": rel, "recorded": recorded, "found": found, "match": found == recorded, "via": "file"}
        entry = sealed.get(rel)
        if found is not None and not row["match"] and entry and entry.get("source_sha256") == recorded and entry.get("sha256") == found:
            row.update({"match": True, "via": "seal_manifest"})
        rows.append(row)
    return rows


def proof_set(package: Path, rel: str | None) -> dict:
    """Executed notebook, HTML and PDF present in a proof set folder."""
    if not rel:
        return {"proof_set": None, "ipynb": False, "html": False, "pdf": False}
    folder = package / rel
    return {"proof_set": rel, **{ext: any(folder.glob(f"*.{ext}")) for ext in ("ipynb", "html", "pdf")}}


def decisions(path: Path) -> dict[str, dict]:
    """Decision id to its date and text, read from a decision log."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = DECISION_LINE.match(line.strip())
        if m:
            out[m.group(2)] = {"date": m.group(1), "text": m.group(3)}
    return out
