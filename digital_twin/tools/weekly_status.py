#!/usr/bin/env python3
"""Weekly status report: collect the week's sources, render tables and the open-items document from items.yaml, diff against the previous week, print the PDF on the faculty example layout, and check it."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
REPORTS = PACKAGE / "docs/reports/weekly_status"
TEMPLATE = REPORTS / "template"
SECTIONS = ("this_week", "next_week", "tasks", "handoffs", "risks", "open_items")
TABLE_SECTIONS = ("this_week", "next_week", "tasks", "handoffs", "risks")
HANDOFF_VALUES = ("Yes", "No", "Partially")
STATUS_CLASS = {"GREEN": "status-met", "YELLOW": "status-partial", "RED": "status-not-met"}
TASK_STATUS = {"Done": "status-met", "Partially": "status-partial", "Not started": "status-not-met"}
WAIT_PATTERN = (
    r"\b(sign-?offs?|signatures?|signers?)\b"
    r"|\b(Group [23]|G[23])\b[^.;]*\b(receipts?|accept\w*|approv\w*|confirm\w*|acknowledg\w*|records? it)\b"
    r"|\b(receipts?|accept\w*|approv\w*|confirm\w*|acknowledg\w*) (from|by) (Group [23]|G[23]|the recipients?|recipients?|consumers?)\b"
    r"|\b(consumer|integration|recipient)s?'?s? receipts?\b"
)
# an executive report states results and plain task descriptions; the evidence trail stays in items.yaml and the open-items document
EXEC_RULES = (
    ("decision_id", r"\bD-(?:[a-z][a-z0-9]*-)?\d{3}\b"),
    ("request_number", r"(?i)\b(?:pull |merge )?requests? (?:#|no\. )?\d+\b|\bPRs? ?#?\d+\b|(?<![\w/&(])#\d+\b"),
    ("job_number", r"(?i)\b(?:slurm )?jobs? \d{3,}\b|\bslurm:\d+\b"),
    ("test_or_gate_count", r"(?i)\b\d[\d,]* (?:of|out of) \d[\d,]*(?: [a-z-]+){0,3} (?:gates?|checks?|tests?|criteria|steps|stages|judged|digests)\b|\b(?:pass(?:es|ed|ing)?|green|fails?|failed) (?:on )?\d[\d,]* of \d[\d,]*\b|\b\d[\d,]* (?:unit |pytest )?tests?\b|\bGATE-\d+\b|\(\d[\d,]* of \d[\d,]*\)"),
    ("run_identifier", r"(?i)\b(?:attempts?|runs?|records?|commits?) [0-9a-f]{6,40}\b"),
    ("presentation_lighting", r"(?i)\bpresentation\b|\bgallery fill\b|\bfill light\b|\bdisplay stretch\b|\bstretch and gamma\b|\blight/dark\b"),
    ("group_number", r"\bGroups? \d+\b|\(Group \d+\)|\bG[1-3](?![-\w])"),
    ("internal_id", r"\b(?:[A-Z]{2,4}-\d{1,3}[a-zA-Z]?|H-\d{2}a?|R-[A-Z][A-Z-]+|CP\d+[a-z]?)\b"),
)
BLOCK = re.compile(r"(<!-- weekly:(?P<name>[a-z_]+) -->\n)(?P<body>.*?)(<!-- /weekly:(?P=name) -->)", re.S)


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def digest(path: Path) -> str:
    """SHA-256 of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    """Write text through a temporary file, then replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """One git command in the package's repository."""
    return subprocess.run(["git", "-C", str(PACKAGE), *args], capture_output=True, text=True, check=check)


def main_ref() -> str:
    """Local ref of canonical main that fetch writes."""
    return knob("DT_REPORT_GIT_REF", "refs/weekly/main")


def request_ref(number: int) -> str:
    """Local ref of one request head that fetch writes."""
    return f"refs/weekly/pull/{int(number)}"


def notebook_refs(items: dict) -> list[tuple[str, str]]:
    """The week's notebook request heads as (local ref, label) pairs."""
    return [(request_ref(n), f"request {int(n)}") for n in items.get("notebook_requests", [])]


def ref_exists(ref: str) -> bool:
    """Whether a ref resolves to a commit in this clone."""
    return git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False).returncode == 0


def missing_refs(items: dict) -> list[str]:
    """Refs the notebook map and collect need that this clone has not fetched."""
    return [ref for ref in [main_ref(), *(r for r, _ in notebook_refs(items))] if not ref_exists(ref)]


def week_dir(stamp: str) -> Path:
    """Assets folder of one report week, named by its date stamp."""
    return REPORTS / "assets" / stamp


def load_items(stamp: str) -> dict:
    """Load and validate the items file of one week."""
    path = week_dir(stamp) / "items.yaml"
    raw = path.read_text(encoding="utf-8")
    cut = [n for n, line in enumerate(raw.splitlines(), 1) if not line.lstrip().startswith("#") and re.search(r"\s#", line) and not re.search(r"""^\s*(- )?[\w]*:?\s*['"]""", line)]
    if cut:
        raise SystemExit(f"{path}: lines {cut} carry an unquoted ' #', which YAML reads as a comment and silently truncates; write 'request 63' or quote the value")
    items = yaml.safe_load(raw)
    if items.get("schema") != "dt-weekly-items-v1":
        raise SystemExit(f"{path}: schema {items.get('schema')!r} is not dt-weekly-items-v1")
    ids = [row["id"] for section in SECTIONS for row in items.get(section, [])]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise SystemExit(f"{path}: duplicate ids {duplicates}")
    print(f"[ITEMS] {path} sha256={digest(path)[:12]} " + " ".join(f"{s}={len(items.get(s, []))}" for s in SECTIONS), flush=True)
    return items


def week_stamp(items: dict) -> str:
    """Week folder name of an items file, the report stem without its suffix, so a revision names its own folder."""
    return items["report_stem"].removesuffix("_group1_weekly_status")


def report_md(items: dict) -> Path:
    """Report markdown path named by the items file."""
    return REPORTS / f"{items['report_stem']}.md"


def people(names: list[str] | str) -> str:
    """Join assignee names for a table cell."""
    return names if isinstance(names, str) else ", ".join(names)


def cell(text: object) -> str:
    """Escape one markdown table cell."""
    return " ".join(str(text).split()).replace("|", "\\|")


def short_date(value: object, iso_strings: bool = False) -> str:
    """Render a date as the example does, for example Sep 05; an executive week also renders ISO date strings that way."""
    if iso_strings and isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        value = date.fromisoformat(value)
    if isinstance(value, date):
        return value.strftime("%b %d")
    return str(value)


def executive(items: dict) -> bool:
    """Whether the week follows the executive report style (from October 8 revision 2; init carries it)."""
    return items.get("report_style") == "executive"


def row_notes(items: dict, row: dict) -> str:
    """A row's notes, led in an executive week by the plain sentence saying what the task is."""
    if executive(items) and row.get("what"):
        return f"{row['what']} {row.get('notes', '')}".strip()
    return row.get("notes", "")


def media_problems(items: dict, folder: Path) -> list[str]:
    """In a captioned week: every figure, report or option, and every video carries a caption and a purpose a reader can follow without the report around it."""
    if items.get("media_rule") != "captioned":
        return []
    min_caption, min_purpose = int(knob("DT_REPORT_MIN_CAPTION_WORDS", "15")), int(knob("DT_REPORT_MIN_PURPOSE_WORDS", "8"))
    manifest = folder / "figures_manifest.json"
    if not manifest.is_file():
        return [f"{folder.name}/figures_manifest.json missing; build the figures"]
    media = [(f"figure {r['file']}", r) for r in json.loads(manifest.read_text(encoding="utf-8"))["figures"]] + [(f"video {v['id']}", v) for v in items.get("videos", [])]
    problems = []
    for name, row in media:
        for field, floor in (("caption", min_caption), ("purpose", min_purpose)):
            words = len(str(row.get(field, "")).split())
            if words < floor:
                problems.append(f"{name} has a {field} of {words} words against a minimum of {floor}")
        hits = sorted({m.group(0) for rule_name, default in EXEC_RULES for m in re.finditer(knob(f"DT_REPORT_EXEC_{rule_name.upper()}", default), f"{row.get('caption', '')} {row.get('purpose', '')}")})
        if hits:
            problems.append(f"{name} caption or purpose names the evidence trail {hits[:6]}")
    return problems


def exec_style_problems(items: dict, text: str) -> list[str]:
    """In an executive week: evidence-trail references in the report, rows without a plain task description, risks not re-assessed this week, two open risks on one open item, and an empty next week."""
    if not executive(items):
        return []
    body = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    problems = []
    for name, default in EXEC_RULES:
        rule = re.compile(knob(f"DT_REPORT_EXEC_{name.upper()}", default))
        hits = sorted({m.group(0) for m in rule.finditer(body)})
        if hits:
            problems.append(f"executive report names {name.replace('_', ' ')}s {hits[:8]}; keep them in items.yaml evidence and the open-items document")
    undescribed = [f"{s} {r['id']}" for s in ("this_week", "next_week", "tasks") for r in items.get(s, []) if not str(r.get("what", "")).strip()]
    if undescribed:
        problems.append(f"rows without `what`, the plain sentence saying what the task is: {undescribed}")
    open_risks = [r for r in items.get("risks", []) if r.get("status", "open") == "open"]
    stale = [r["id"] for r in open_risks if str(r.get("reviewed", "")) != str(items["report_date"])]
    if stale:
        problems.append(f"open risks not re-assessed this week (set `reviewed: {items['report_date']}` after updating the issue, or close the risk): {stale}")
    seen: dict[str, str] = {}
    for r in open_risks:
        if r.get("open_item") in seen:
            problems.append(f"open risks {seen[r['open_item']]} and {r['id']} repeat one open item {r['open_item']}; merge them")
        seen.setdefault(r.get("open_item"), r["id"])
    if not items.get("next_week"):
        problems.append("next_week has no rows")
    return problems


def table(header: list[str], align: list[str], rows: list[list[str]]) -> str:
    """Markdown pipe table."""
    marks = {"l": "-----", "c": ":---:"}
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(marks[a] for a in align) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def task_cell(row: dict) -> str:
    """Bold Task cell that always shows the row's task cards: the task text when it names one, otherwise the text with its cards appended."""
    text = row.get("task", "")
    if not text:
        return f"**{', '.join(row['cards'])}**"
    if any(card in text for card in row["cards"]):
        return f"**{text}**"
    return f"**{text} ({', '.join(row['cards'])})**"


def status_badge(value: str) -> str:
    """On-track badge using the shared status classes."""
    return f'<span class="status {STATUS_CLASS[value]}">{value}</span>'


def task_badge(value: str) -> str:
    """Task status badge using the shared status classes."""
    return f'<span class="status {TASK_STATUS[value]}">{value}</span>'


def open_rows(items: dict) -> list[tuple[str, dict]]:
    """Every row of the report that is not finished: this week not completed, all of next week, tasks not done, handoffs not made."""
    rows = [("this_week", r) for r in items.get("this_week", []) if r.get("completed") != "Yes"]
    rows += [("next_week", r) for r in items.get("next_week", [])]
    rows += [("tasks", r) for r in items.get("tasks", []) if r.get("status") != "Done"]
    rows += [("handoffs", r) for r in items.get("handoffs", []) if r.get("handoff") != "Yes"]
    return rows


def open_note_problems(items: dict) -> list[str]:
    """Open rows whose notes do not state what is missing and the next step, once the week carries a task table."""
    if not items.get("tasks"):
        return []
    markers = [m for m in knob("DT_REPORT_OPEN_NOTE_MARKERS", "Missing:,Next:").split(",") if m]
    return [f"{section} {r['id']} notes lack {[m for m in markers if m not in r.get('notes', '')]}" for section, r in open_rows(items) if any(m not in r.get("notes", "") for m in markers)]


def wait_problems(items: dict) -> list[str]:
    """Open rows and open-item closing tests that make completion wait on another group's receipt, sign-off, acceptance or confirmation, once the week declares that publication completes a task."""
    if items.get("completion_rule") != "publication":
        return []
    rule = re.compile(knob("DT_REPORT_WAIT_PATTERN", WAIT_PATTERN), re.I)
    texts = [(f"{section} {r['id']}", r.get("notes", "")) for section, r in open_rows(items)]
    texts += [(f"open item {r['id']} closing test", " ".join(r.get("done_when", []))) for r in items.get("open_items", []) if r.get("status", "open") == "open"]
    return [f"{where} waits on another group ({hit.group(0)!r}); publication completes a task" for where, text in texts if (hit := rule.search(text))]


def task_coverage_problems(items: dict) -> list[str]:
    """Plan cards the task table does not list, and task rows with a status outside Done, Partially and Not started."""
    if not items.get("tasks"):
        return []
    listed = {c for r in items["tasks"] for c in r.get("cards", [])}
    problems = [f"plan cards missing from the task table: {sorted(set(card_titles()) - listed)}"] if set(card_titles()) - listed else []
    bad = [r["id"] for r in items["tasks"] if r.get("status") not in TASK_STATUS]
    return problems + ([f"task rows without Done, Partially or Not started: {bad}"] if bad else [])


def render_blocks(items: dict) -> dict[str, str]:
    """Markdown for every generated block of the report."""
    report_day = items["report_date"]
    meta = table(["Report Date", "Capstone Project Team"], ["l", "l"], [[f"**{report_day:%B} {report_day.day}, {report_day.year}**", items["team"]]])
    this_week = table(
        ["Task", "Completed", "Due", "Assigned To", "Notes"],
        ["l", "c", "c", "l", "l"],
        [[task_cell(r), r["completed"], r["due"], people(r["assigned"]), row_notes(items, r)] for r in items["this_week"]],
    )
    next_week = table(
        ["Task", "Due Date", "On Track?", "Assigned To", "Notes"],
        ["l", "c", "c", "l", "l"],
        [[task_cell(r), r["due"], status_badge(r["on_track"]), people(r["assigned"]), row_notes(items, r)] for r in items["next_week"]],
    )
    handoffs = table(
        ["Task", "Handoff", "Due Date", "Assigned To", "Location", "Notes"],
        ["l", "c", "c", "l", "l", "l"],
        [[task_cell(r), r["handoff"], r["due"], people(r["assigned"]), r["location"], r["notes"]] for r in items.get("handoffs", [])],
    )
    if items.get("location_roots"):
        handoffs = f"{items['location_roots']}\n\n{handoffs}"
    open_risks = [r for r in items["risks"] if r.get("status", "open") == "open"]
    risks = table(["Task", "Issue", "Assigned To", "Date"], ["l", "l", "l", "c"], [[task_cell({"cards": r["cards"]}), r["issue"], people(r["assigned"]), short_date(r["date"], executive(items))] for r in open_risks])
    blocks = {"meta": meta, "this_week": this_week, "next_week": next_week, "handoffs": handoffs, "risks": risks}
    if items.get("tasks"):
        blocks["tasks"] = table(
            ["Task", "Status", "Due", "Assigned To", "Notes"],
            ["l", "c", "c", "l", "l"],
            [[task_cell(r), task_badge(r["status"]), r["due"], people(r["assigned"]), row_notes(items, r)] for r in items["tasks"]],
        )
    return blocks


def fill_blocks(text: str, blocks: dict[str, str], path: Path) -> str:
    """Replace every marked block in a document with its generated body."""
    found = {m.group("name") for m in BLOCK.finditer(text)}
    missing = sorted(set(blocks) - found)
    if missing:
        raise SystemExit(f"{path}: missing generated blocks {missing}; the template marks each with <!-- weekly:NAME --> and <!-- /weekly:NAME -->")
    return BLOCK.sub(lambda m: m.group(1) + blocks[m.group("name")] + m.group(4), text)


def previous_items(items: dict) -> dict | None:
    """Items of the previous week when it has an items file."""
    previous = items.get("previous")
    path = week_dir(str(previous)) / "items.yaml" if previous else None
    if path is None or not path.is_file():
        print(f"[DIFF] previous={previous} has no items.yaml; this week is the baseline", flush=True)
        return None
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def diff(items: dict, before: dict | None) -> dict[str, list[str]]:
    """Changes by section between two weeks, keyed by stable item id."""
    watched = ("completed", "on_track", "handoff", "due", "assigned", "location", "status", "date", "cards")
    changes: dict[str, list[str]] = {}
    for section in SECTIONS:
        now = {r["id"]: r for r in items.get(section, [])}
        was = {r["id"]: r for r in (before or {}).get(section, [])}
        lines = []
        for key in sorted(now.keys() - was.keys()) if before else []:
            lines.append(f"- **New {key}:** {now[key].get('task') or now[key].get('title') or now[key].get('issue')}")
        for key in was.keys() - now.keys():
            lines.append(f"- **Dropped {key}:** {was[key].get('task') or was[key].get('title') or was[key].get('issue')}")
        for key in sorted(now.keys() & was.keys()):
            for field in watched:
                if field in now[key] and now[key].get(field) != was[key].get(field):
                    lines.append(f"- **{key} {field}:** {people(was[key].get(field, 'none')) if field == 'assigned' else was[key].get(field, 'none')} to {people(now[key][field]) if field == 'assigned' else now[key][field]}")
        closed = [r for r in now.values() if r.get("status") == "closed" and (not before or was.get(r["id"], {}).get("status") != "closed")]
        lines += [f"- **Closed {r['id']}:** {r.get('title') or r.get('issue')} ({r.get('closed', 'no closure note')})" for r in closed]
        changes[section] = sorted(lines)
    return changes


def render_changes(items: dict, changes: dict[str, list[str]], before: dict | None) -> str:
    """Markdown summary of what changed since the previous week."""
    report_day = items["report_date"]
    head = [f"# Changes For {report_day:%B} {report_day.day}, {report_day.year}", ""]
    if before is None:
        head += [f"Baseline week: `{items.get('previous')}` has no items file, so every row is new. {items.get('baseline_note', '')}".strip(), ""]
    titles = {"this_week": "This Week's Milestones", "next_week": "Next Week's Milestones", "tasks": "Task Status", "handoffs": "Handoff Status", "risks": "Risk And Issue History", "open_items": "Open Items"}
    for section in SECTIONS:
        head += [f"## {titles[section]}", ""] + (changes[section] or ["None"]) + [""]
    return "\n".join(head)


def render_open_items(items: dict, changes: dict[str, list[str]], before: dict | None, items_path: Path) -> str:
    """The open-items action document, generated from items.yaml."""
    report_day = items["report_date"]
    rel = items_path.relative_to(PACKAGE).as_posix()
    rows = items["open_items"]
    open_rows = [r for r in rows if r.get("status", "open") == "open"]
    out = ["# Group 1 Open Items", "", f"Status as of {report_day:%B} {report_day.day}, {report_day.year}. Generated from `{rel}` by `python tools/weekly_status.py render {week_stamp(items)}`; edit the items file, never this page. Each item names its task cards, owner, due date, the files to work in, the steps per person and the test that closes it.", ""]
    out += ["## Working Rules", ""] + [f"- {line}" for line in items.get("working_rules", [])] + [""]
    out += ["## Changed Since Last Report", ""]
    if before is None:
        out += [f"- **Baseline:** {items.get('baseline_note', 'first week generated from an items file')}"]
    out += changes["open_items"] or (["- **None**"] if before else [])
    out += ["", "## By Person", ""]
    for person in items["members"]:
        mine = [r for r in open_rows if person in r["assigned"]]
        if mine:
            out.append(f"- **{person}:** " + "; ".join(f"{r['id']} {r['title']} (due {r['due']})" for r in mine) + ".")
    for r in open_rows:
        out += ["", f"## {r['id']} {r['title']}", ""]
        out.append(f"- **Cards:** {', '.join(r['cards'])}. **Assigned:** {people(r['assigned'])}. **Due:** {r['due']}. **Raised:** {short_date(r['raised'])}.")
        out.append(f"- **Why it matters:** {' '.join(r['why'].split())}")
        out.append(f"- **Where it stands:** {' '.join(r['state'].split())}")
        out.append("- **Files:** " + "; ".join(f"`{f}`" for f in r["files"]) + ".")
        for person, steps in r["steps"].items():
            out += [f"- **{person}:**"] + [f"    {n}. {' '.join(s.split())}" for n, s in enumerate(steps, 1)]
        out.append("- **Done when:** " + " ".join(" ".join(d.split()) for d in r["done_when"]))
    closed = [r for r in rows if r.get("status") == "closed"]
    out += ["", "## Closed", ""] + ([f"- **{r['id']} {r['title']}:** {' '.join(r['closed'].split())}" for r in closed] or ["- **None**"])
    return "\n".join(out) + "\n"


def card_titles() -> dict[str, str]:
    """Task card titles read from the active plan's card headings."""
    plan = PACKAGE / knob("DT_REPORT_PLAN", "plans/active/group1_digital_twin_project_plan.md")
    titles = {}
    for match in re.finditer(r"^### (G1-\d{2}S?) (.+?)(?: \(.*\))?$", plan.read_text(encoding="utf-8"), re.M):
        titles[match.group(1)] = match.group(2).strip()
    return titles


def notebook_title(text: str, stem: str) -> str:
    """First markdown heading of a percent-format notebook, without its number."""
    match = re.search(r"^# #+ (?:\d+\.\s*)?(.+)$", text, re.M)
    return match.group(1).strip() if match else stem


def proof_set_record(name: str, manifest: dict, where: str) -> dict:
    """What a proof-set manifest says about its executed notebook and exports."""
    files = manifest.get("files", [])
    stages = sorted({f["stage"] for f in files if f.get("stage")})
    jobs = sorted({str(f["slurm_job_id"]) for f in files if f.get("slurm_job_id")})
    return {"name": name, "stages": stages, "jobs": jobs, "created": manifest.get("created_utc", ""), "where": where, "files": [f["path"] for f in files if f.get("kind") in ("ipynb", "html", "pdf")]}


def notebook_inventory(items: dict) -> dict:
    """Published and pending notebook sources and proof sets, from the published package and the week's notebook branches."""
    root = Path(knob("DT_REPORT_NOTEBOOK_ROOT", "/data/groups/digital_twin"))
    ref = main_ref()
    absent = missing_refs(items)
    if absent:
        raise SystemExit(f"refs not fetched in this clone: {absent}; run `python tools/weekly_status.py fetch {items['report_date'].isoformat()}` first")
    sources = {p.stem: {"path": str(p), "title": notebook_title(p.read_text(encoding="utf-8"), p.stem), "where": "published"} for p in sorted(root.glob("notebooks/**/*.py")) if p.name != "__init__.py" and "__pycache__" not in p.parts}
    proofs = [proof_set_record(m.parent.name, json.loads(m.read_text(encoding="utf-8")), "published") for m in sorted(root.glob("docs/notebooks/*/manifest.json"))]
    for branch, label in notebook_refs(items):
        head = git("rev-parse", "--short=8", branch).stdout.strip()
        where = f"{label} at {head}"
        listed = git("ls-tree", "-r", "--full-tree", "--name-only", branch, "--", "digital_twin/notebooks", "digital_twin/docs/notebooks").stdout.split()
        for path in listed:
            if not (path.endswith(".py") or path.endswith("/manifest.json")):
                continue
            if git("cat-file", "-e", f"{ref}:{path}", check=False).returncode == 0:
                continue
            body = git("show", f"{branch}:{path}").stdout
            relative = path.removeprefix("digital_twin/")
            if path.endswith(".py") and ("/notebooks/experiments/" in path or "/notebooks/syntheses/" in path):
                stem = Path(path).stem
                sources.setdefault(stem, {"path": f"{where}: {relative}", "title": notebook_title(body, stem), "where": where})
            elif path.endswith("/manifest.json") and Path(path).parent.name not in {run["name"] for run in proofs}:
                proofs.append(proof_set_record(Path(path).parent.name, json.loads(body), where))
    print(f"[NOTEBOOKS] root={root} main={ref} sources={len(sources)} proof_sets={len(proofs)} requests={[label for _, label in notebook_refs(items)]}", flush=True)
    return {"root": str(root), "sources": sources, "proofs": proofs}


def render_notebook_map(items: dict, inventory: dict, mapping: dict[str, list[str]]) -> str:
    """Notebook-to-task map grouped by task card, with full paths to every source and executed proof set."""
    report_day = items["report_date"]
    root = inventory["root"]
    titles = card_titles()
    stems = sorted(set(inventory["sources"]) | {s for p in inventory["proofs"] for s in p["stages"]})
    by_card: dict[str, list[str]] = {}
    for stem in stems:
        for card in mapping.get(stem, []):
            by_card.setdefault(card, []).append(stem)
    out = [f"# Notebook Map For {report_day:%B} {report_day.day}, {report_day.year}", "", f"Every Group 1 notebook by the task card it serves, with the full path of its source script and of each executed proof set (notebook, HTML, PDF). Published paths are under `{root}`; a notebook still in an open request names the request, its head commit and its package path until the request merges, and `python tools/weekly_status.py fetch {week_stamp(items)}` brings each request head into this clone as `refs/weekly/pull/<number>`. Generated by `python tools/weekly_status.py render {week_stamp(items)}` from `docs/reports/notebook_tasks.yaml`, which assigns cards to notebooks.", ""]
    for card in sorted(by_card, key=lambda c: (c[:2], int(re.sub(r"\D", "", c.split("-")[1])), c)):
        out += [f"## {card} {titles.get(card, '')}".rstrip(), ""]
        for stem in by_card[card]:
            source = inventory["sources"].get(stem)
            title = source["title"] if source else stem
            out.append(f"- **{title}** (`{stem}`)")
            out.append(f"    - **Source:** `{source['path']}`" if source else "    - **Source:** runs inside a multi-stage chain; see its proof sets")
            runs = sorted((p for p in inventory["proofs"] if stem in p["stages"]), key=lambda p: p["created"], reverse=True)

            def folder(run: dict) -> str:
                return f"{root}/docs/notebooks/{run['name']}" if run["where"] == "published" else f"{run['where']}: docs/notebooks/{run['name']}"

            if runs:
                latest = runs[0]
                files = [f for f in latest["files"] if len(latest["stages"]) == 1 or Path(f).stem == stem]
                chain = f", chain of {len(latest['stages'])} stages" if len(latest["stages"]) > 1 else ""
                base = folder(latest).rsplit("/", 1)[0]
                out.append(f"    - **Latest run {latest['name']}** ({latest['created'][:10]}, job {', '.join(latest['jobs']) or 'none'}{chain}): " + "; ".join(f"`{base}/{f}`" for f in files))
            if len(runs) > 1:
                out.append("    - **Earlier runs:** " + "; ".join(f"`{folder(run)}` ({run['created'][:10]})" for run in runs[1:]))
            if not runs:
                out.append("    - **Proof set:** none yet")
        out.append("")
    return "\n".join(out)


def location_problems(items: dict) -> list[str]:
    """Handoff locations claimed as published that do not exist; clauses saying after, not yet or planned are destinations, not claims."""
    roots = {"assets/": Path(knob("DT_REPORT_ASSETS_ROOT", "/data/shared/assets")), "package/": Path(knob("DT_REPORT_NOTEBOOK_ROOT", "/data/groups/digital_twin"))}
    missing = []
    for row in items.get("handoffs", []):
        for clause in str(row.get("location", "")).split(";"):
            if re.search(r"\b(after|not yet|planned|will)\b", clause):
                continue
            for token in re.findall(r"\b(?:assets|package)/[^\s;,]+", clause):
                prefix = token.split("/", 1)[0] + "/"
                target = roots[prefix] / token[len(prefix):]
                if not target.exists():
                    missing.append(f"{row['id']} {token}")
    return missing


def cmd_render(args: argparse.Namespace) -> int:
    """Write the report tables, the open-items document and the change summary."""
    items = load_items(args.stamp)
    md = report_md(items)
    before = previous_items(items)
    changes = diff(items, before)
    if not md.is_file():
        raise SystemExit(f"{md} does not exist; run init first")
    text = fill_blocks(md.read_text(encoding="utf-8"), render_blocks(items), md)
    atomic_write(md, text)
    print(f"[RENDER] report {md.relative_to(PACKAGE)} bytes={len(text.encode())}", flush=True)
    atomic_write(week_dir(args.stamp) / "changes.md", render_changes(items, changes, before))
    print("[RENDER] changes " + " ".join(f"{s}={len(changes[s])}" for s in SECTIONS), flush=True)
    manifest = week_dir(args.stamp) / "figures_manifest.json"
    if manifest.is_file():
        figures = json.loads(manifest.read_text(encoding="utf-8"))["figures"]
        in_report = set(re.findall(r"!\[[^\]]*\]\(assets/[^/]+/([^)]+)\)", text))
        gallery = [f"# Figure Options For {items['report_date']:%B} {items['report_date'].day}, {items['report_date'].year}", "", "Every figure built for this week from `figures_spec.json`. To use an option in the report, replace the image path in the report markdown and its caption, keep the report at five figures, then run `render`, `pdf` and `check`. Sources and the numbers each figure shows are in `figures_manifest.json`.", ""]
        for row in figures:
            status = "in the report" if row["file"] in in_report else "option"
            gallery += [f"## {row['file']}", "", f"![]({row['file']})", "", f"- **Status:** {status}. **Size:** {row['px'][0]} by {row['px'][1]} px. **Sources:** {len(row['sources'])}.", f"- **Caption:** {row['caption']}"]
            gallery += [f"- **Purpose:** {row['purpose']}", ""] if row.get("purpose") else [""]
        if items.get("videos"):
            gallery += ["## Videos", ""]
            for video in items["videos"]:
                gallery += [f"### {video['id']}", "", f"- **Title:** {video['title']}", f"- **File:** `{video['path']}`"]
                gallery += [f"- **{k.title()}:** {video[k]}" for k in ("caption", "purpose") if video.get(k)] + [""]
        atomic_write(week_dir(args.stamp) / "figure_options.md", "\n".join(gallery))
        print(f"[RENDER] figure options {len(figures)} figures, {len(in_report)} in the report", flush=True)
    mapping = yaml.safe_load((PACKAGE / "docs/reports/notebook_tasks.yaml").read_text(encoding="utf-8"))["notebooks"]
    notebook_map = render_notebook_map(items, notebook_inventory(items), mapping)
    atomic_write(week_dir(args.stamp) / "notebook_map.md", notebook_map)
    atomic_write(PACKAGE / "docs/reports/notebook_index.md", notebook_map)
    print(f"[RENDER] notebook map {week_dir(args.stamp).name}/notebook_map.md and docs/reports/notebook_index.md", flush=True)
    target = PACKAGE / items.get("open_items_doc", "docs/reports/open_items.md")
    atomic_write(target, render_open_items(items, changes, before, week_dir(args.stamp) / "items.yaml"))
    print(f"[RENDER] open items {target.relative_to(PACKAGE)} open={sum(1 for r in items['open_items'] if r.get('status', 'open') == 'open')} closed={sum(1 for r in items['open_items'] if r.get('status') == 'closed')}", flush=True)
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    """Start a week: carry the previous items forward and copy the report template."""
    target = week_dir(args.stamp)
    if (target / "items.yaml").exists():
        raise SystemExit(f"{target / 'items.yaml'} exists; a week is initialised once")
    source = week_dir(args.previous) / "items.yaml"
    items = yaml.safe_load(source.read_text(encoding="utf-8"))
    items["report_date"] = date.fromisoformat(args.stamp[:10])
    items["report_stem"] = f"{args.stamp}_group1_weekly_status"
    items["previous"] = args.previous
    items.pop("baseline_note", None)
    items["report_style"] = "executive"
    items["media_rule"] = "captioned"
    if args.stamp[:10] != args.previous[:10]:
        # a new week: next week's rows become this week's, and next week is written afresh so no id repeats
        items["this_week"] = [{**{k: r[k] for k in ("id", "task", "what", "cards", "due", "assigned") if k in r}, "completed": "pending", "notes": r.get("notes", "")} for r in items["next_week"]]
        items["next_week"] = []
        # every open risk is re-assessed each week: updated with a new `reviewed` date, or closed
        for r in items["risks"]:
            r.pop("reviewed", None)
        # made handoffs and closed risks and items stay with the week that finished them; a same-day revision keeps them
        items["handoffs"] = [r for r in items.get("handoffs", []) if r.get("handoff") != "Yes"]
        items["risks"] = [r for r in items["risks"] if r.get("status", "open") == "open"]
        items["open_items"] = [r for r in items["open_items"] if r.get("status", "open") == "open"]
    atomic_write(target / "items.yaml", yaml.safe_dump(items, sort_keys=False, allow_unicode=True, width=10_000))
    md = REPORTS / f"{items['report_stem']}.md"
    if not md.exists():
        shutil.copyfile(TEMPLATE / "weekly_report_template.md", md)
    print(f"[INIT] {target / 'items.yaml'} carried from {source}; this_week rows start as completed=pending and check refuses them until set; report {md.relative_to(PACKAGE)}", flush=True)
    return 0


def redaction_rule() -> re.Pattern:
    """Sentences naming credentials or their handling, which stay in the administrator's private notes and out of the published sources."""
    return re.compile(knob("DT_REPORT_REDACT_PATTERN", r"(?i)\b(api[ -]?keys?|(?:access|repository|bearer|auth\w*) tokens?|tokens? needs? rotation|passwords?)\b"))


def redact_sentences(text: str, rule: re.Pattern) -> tuple[str, int]:
    """The text with every sentence the rule matches withheld, and how many were."""
    kept, withheld = [], 0
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if rule.search(sentence):
            withheld += 1
            kept.append("[sentence withheld by the collect redaction rule]")
        else:
            kept.append(sentence)
    return " ".join(kept), withheld


# published files name no home or scratch folder (the private-path gate), so excerpts carry the pack's account-neutral tokens
PRIVATE_FOLDERS = (
    (re.compile(r"/data/scratch/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"), "${DT_PRIVATE_SCRATCH}"),
    (re.compile(r"/data/scratch2/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"), "${DT_PRIVATE_SCRATCH2}"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"), "${HOME}"),
)


def cmd_collect(args: argparse.Namespace) -> int:
    """Digest the week's decisions, agent logs, merged requests and published assets so only new inputs are reviewed."""
    since, until = date.fromisoformat(args.since), date.fromisoformat(args.until or args.stamp[:10])
    decisions_path = Path(knob("DT_REPORT_DECISIONS", "/data/groups/digital_twin/decisions.md"))
    logs_dir = Path(knob("DT_REPORT_AGENT_LOGS", "/data/groups/digital_twin/agent_logs"))
    asset_root = Path(knob("DT_REPORT_ASSET_ROOT", "/data/shared/assets/digital_twin"))
    git_ref = main_ref()
    if not ref_exists(git_ref):
        raise SystemExit(f"{git_ref} is not fetched in this clone; run `python tools/weekly_status.py fetch {args.stamp}` first")
    redact = redaction_rule()
    withheld = tokenized = 0

    def scrub(text: str) -> str:
        nonlocal withheld, tokenized
        text, count = redact_sentences(text, redact)
        withheld += count
        for pattern, token in PRIVATE_FOLDERS:
            text, count = pattern.subn(token, text)
            tokenized += count
        return text

    print(f"[COLLECT] window {since} to {until} decisions={decisions_path} logs={logs_dir} ref={git_ref} assets={asset_root}", flush=True)
    decisions = []
    for line in decisions_path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"- (\d{4}-\d{2}-\d{2}) (D-[\w-]+) (.*)", line)
        if match and since <= date.fromisoformat(match.group(1)) <= until:
            decisions.append({"date": match.group(1), "id": match.group(2), "text": scrub(match.group(3))})
    logs = []
    for path in sorted(logs_dir.glob("20*__*.md")):
        stamp = path.name[:10]
        if since <= date.fromisoformat(stamp) <= until:
            _, user, tool, slug = path.stem.split("__")[:4]
            text = path.read_text(encoding="utf-8")
            result = re.search(r"## 7\. Result\s+(.*?)(\n## |\Z)", text, re.S)
            logs.append({"path": scrub(str(path)), "user": user, "tool": tool, "slug": slug, "result": scrub(" ".join((result.group(1) if result else "").split()))[: int(knob("DT_REPORT_RESULT_CHARS", "400"))]})
    merges = []
    proc = git("log", git_ref, "--merges", f"--since={since}T00:00", f"--until={until}T23:59:59", "--format=%H%x09%ad%x09%s", "--date=short")
    for line in proc.stdout.splitlines():
        sha, day, subject = line.split("\t", 2)
        match = re.match(r"Merge pull request '(.*)' \(#(\d+)\) from ([\w.-]+)/", subject)
        if match:
            merges.append({"request": int(match.group(2)), "title": match.group(1), "author": match.group(3), "date": day, "commit": sha})
    assets = []
    if asset_root.is_dir():
        assets = sorted(str(p) for p in asset_root.iterdir() if p.is_dir() and not p.name.startswith(".") and since <= datetime.fromtimestamp(p.stat().st_mtime, ZoneInfo(knob("AS_LOG_TZ", "America/Los_Angeles"))).date() <= until)
    record = {"schema": "dt-weekly-sources-v1", "since": str(since), "until": str(until), "collected_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "decisions_sha256": digest(decisions_path), "git_ref": git_ref, "git_ref_commit": git("rev-parse", git_ref).stdout.strip(), "redaction_pattern": redact.pattern, "sentences_withheld": withheld, "private_folders_tokenized": tokenized, "decisions": decisions, "agent_logs": logs, "merged_requests": merges, "published_assets": assets}
    target = week_dir(args.stamp)
    atomic_write(target / "sources.json", json.dumps(record, indent=1) + "\n")
    lines = [f"# Sources For The Week {since} To {until}", "", f"Collected {record['collected_utc']} by `python tools/weekly_status.py collect`; review these, not the whole tree.", "", "## Merged Requests", ""]
    lines += [f"- **#{m['request']}** {m['title']} ({m['author']}, {m['date']})" for m in merges] or ["- **None**"]
    lines += ["", "## Published Assets Touched", ""] + ([f"- `{a}`" for a in assets] or ["- **None**"])
    lines += ["", "## Decisions", ""] + ([f"- **{d['id']}** ({d['date']}) {d['text'][: int(knob('DT_REPORT_DECISION_CHARS', '240'))]}" for d in decisions] or ["- **None**"])
    lines += ["", "## Agent Sessions", ""] + ([f"- **{log['user']} {log['slug']}:** {log['result'] or 'no result recorded'}" for log in logs] or ["- **None**"])
    atomic_write(target / "sources.md", "\n".join(lines) + "\n")
    print(f"[COLLECT] merged_requests={len(merges)} decisions={len(decisions)} agent_logs={len(logs)} assets={len(assets)} withheld_sentences={withheld} private_folders_tokenized={tokenized} -> {target / 'sources.md'}", flush=True)
    return 0


def canonical_remote() -> str:
    """The remote of this clone that points at the canonical repository, found by its URL path."""
    named = knob("DT_REPORT_CANONICAL_REMOTE", "")
    if named:
        return named
    path = knob("DT_REPORT_CANONICAL_PATH", "jwst-inspect/jwst_inspect")
    for line in git("remote", "-v").stdout.splitlines():
        name, url, kind = line.split()
        if kind == "(fetch)" and url.rstrip("/").removesuffix(".git").endswith(path):
            return name
    raise SystemExit(f"no remote of this clone points at {path}; add one with `git remote add canonical http://jwst-ws:3970/{path}.git` or set DT_REPORT_CANONICAL_REMOTE")


def cmd_fetch(args: argparse.Namespace) -> int:
    """Fetch canonical main and every notebook request head of the week into refs/weekly/, the refs collect, render and check read."""
    items = load_items(args.stamp)
    remote = canonical_remote()
    specs = [f"+refs/heads/main:{main_ref()}"] + [f"+refs/pull/{int(n)}/head:{request_ref(n)}" for n in items.get("notebook_requests", [])]
    print(f"[FETCH] remote={remote} refs={len(specs)}", flush=True)
    proc = git("fetch", "--no-tags", remote, *specs, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"git fetch {remote} failed: {proc.stderr.strip()}")
    for spec in specs:
        local = spec.split(":", 1)[1]
        print(f"[FETCH] {local} {git('rev-parse', '--short=8', local).stdout.strip()}", flush=True)
    return 0


def figure_rows(body: str, md_dir: Path, text_width_pt: float) -> str:
    """Give each paragraph of images a class and per-image widths that fill the text width at one common height."""
    gap = float(knob("DT_REPORT_FIG_GAP_PT", "4"))
    # one figure per row fills the text width; the cap keeps a tall figure on one page
    max_height = float(knob("DT_REPORT_FIG_ROW_MAX_PT", "420"))
    from PIL import Image

    def row(match: re.Match) -> str:
        sources = re.findall(r'<img src="([^"]+)"', match.group(0))
        aspects = []
        for src in sources:
            with Image.open(md_dir / src) as image:
                aspects.append(image.width / image.height)
        height = min(max_height, (text_width_pt - gap * (len(sources) - 1)) / sum(aspects))
        imgs = "".join(f'<img src="{src}" style="width:{a * height:.1f}pt;height:{height:.1f}pt" alt="">' for src, a in zip(sources, aspects, strict=True))
        return f'<p class="figrow">{imgs}</p>'

    return re.sub(r"<p>(\s*<img [^>]*>\s*)+</p>", row, body)


def to_html(md: Path, items: dict) -> str:
    """Report markdown to styled HTML on the example layout."""
    from markdown_it import MarkdownIt

    renderer = MarkdownIt("commonmark", {"html": True}).enable("table")
    body = renderer.render(md.read_text(encoding="utf-8"))
    width_pt = float(knob("DT_REPORT_TEXT_WIDTH_PT", "564"))
    body = figure_rows(body, md.parent, width_pt)
    body = re.sub(r"<p><em>(Figure[^<]*)</em></p>", r'<p class="caption"><em>\1</em></p>', body)
    kinds = {"Report Date": "meta", "Completed": "this-week", "On Track?": "next-week", "Status": "tasks", "Handoff": "handoffs", "Issue": "risks"}

    def classify(match: re.Match) -> str:
        head = match.group(0)
        for marker, kind in kinds.items():
            if f">{marker}</th>" in head:
                return head.replace("<table>", f'<table class="{kind}">', 1)
        return head

    body = re.sub(r"<table>\s*<thead>.*?</thead>", classify, body, flags=re.S)
    css = Path(knob("DT_REPORT_CSS", str(TEMPLATE / "weekly_report.css"))).read_text(encoding="utf-8")
    footer = html.escape(items["team"])
    return f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(items.get("pdf_title", "Weekly Capstone Project Status Report"))}</title><style>{css}</style></head><body><div class="runfoot">{footer}</div>{body}</body></html>'


def cmd_pdf(args: argparse.Namespace) -> int:
    """Print the report PDF beside its markdown and report pages and fonts."""
    from weasyprint import HTML

    items = load_items(args.stamp)
    md = report_md(items)
    out = md.with_suffix(".pdf")
    started = datetime.now(UTC)
    print(f"[PDF] {md.relative_to(PACKAGE)} -> {out.name} css={knob('DT_REPORT_CSS', 'template/weekly_report.css')}", flush=True)
    document = HTML(string=to_html(md, items), base_url=str(md.parent)).render()
    temporary = out.with_name(out.name + ".tmp")
    document.write_pdf(temporary)
    temporary.replace(out)
    fonts = sorted({font.name.decode().split("+")[-1] for font in document.fonts.values()})
    record = {"schema": "dt-weekly-pdf-render-v1", "pdf": out.name, "sha256": digest(out), "bytes": out.stat().st_size, "pages": len(document.pages), "fonts": fonts, "markdown_sha256": digest(md), "rendered_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    atomic_write(week_dir(args.stamp) / "pdf_render.json", json.dumps(record, indent=1) + "\n")
    print(f"[PDF] wrote {out.name} pages={record['pages']} bytes={record['bytes']} fonts={fonts} elapsed_s={(datetime.now(UTC) - started).total_seconds():.1f}", flush=True)
    return 0


def figure_limit(items: dict) -> tuple[int, list[str]]:
    """The report's figure cap, DT_REPORT_MAX_FIGURES unless the week's `figure_allowance` raises it for a stated reason, and any problem with that allowance."""
    allowance = items.get("figure_allowance")
    if not allowance:
        return int(knob("DT_REPORT_MAX_FIGURES", "5")), []
    min_words = int(knob("DT_REPORT_MIN_ALLOWANCE_WORDS", "12"))
    words = len(str(allowance.get("reason", "")).split())
    problems = [] if words >= min_words else [f"figure_allowance reason has {words} words against a minimum of {min_words}; say what the extra figures answer"]
    return int(allowance["max"]), problems


def cmd_check(args: argparse.Namespace) -> int:
    """Refuse a report that breaks the page limit, loses a figure, leaves a row pending or drifts from its items file."""
    items = load_items(args.stamp)
    md = report_md(items)
    text = md.read_text(encoding="utf-8")
    problems = []
    # 0 means no page limit; the owner lifted the five-page cap when the task table joined the report
    max_pages = int(knob("DT_REPORT_MAX_PAGES", "0"))
    max_figures, allowance_problems = figure_limit(items)
    problems += allowance_problems
    pdf = md.with_suffix(".pdf")
    render_record = week_dir(args.stamp) / "pdf_render.json"
    if not pdf.is_file() or not render_record.is_file():
        problems.append(f"{pdf.name} or its pdf_render.json missing; run pdf")
    else:
        record = json.loads(render_record.read_text(encoding="utf-8"))
        if record["sha256"] != digest(pdf) or record["markdown_sha256"] != digest(md):
            problems.append(f"{pdf.name} was not rendered from the current {md.name}; run pdf")
        print(f"[CHECK] pages detected={record['pages']} configured_max={max_pages or 'none'} fonts={record['fonts']}", flush=True)
        if max_pages and record["pages"] > max_pages:
            problems.append(f"{record['pages']} pages against a maximum of {max_pages}")
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    print(f"[CHECK] figures detected={len(images)} configured_max={max_figures}", flush=True)
    if len(images) > max_figures:
        problems.append(f"{len(images)} figures against a maximum of {max_figures}")
    for src in images:
        path = md.parent / src
        # a revision reuses its week's figures, so each figure is checked against the manifest of the folder it lives in
        manifest = path.parent / "figures_manifest.json"
        listed = {row["file"]: row for row in json.loads(manifest.read_text(encoding="utf-8"))["figures"]} if manifest.is_file() else {}
        if not path.is_file():
            problems.append(f"figure {src} missing")
        elif path.name not in listed or listed[path.name]["sha256"] != digest(path):
            problems.append(f"figure {src} absent from {manifest.parent.name}/figures_manifest.json or changed since it was built")
    problems += task_coverage_problems(items)
    problems += open_note_problems(items)
    problems += wait_problems(items)
    problems += exec_style_problems(items, text)
    problems += media_problems(items, week_dir(args.stamp))
    pending = [r["id"] for r in items["this_week"] if r["completed"] not in ("Yes", "Partially", "No")]
    if pending:
        problems.append(f"this_week rows without a completed value: {pending}")
    card_pattern = re.compile(knob("DT_REPORT_CARD_PATTERN", r"^(G[1-3]-\d{2}S?|X-\d{2}S?)$"))
    missing_assets = location_problems(items)
    if missing_assets:
        problems.append(f"handoff locations claimed as published that do not exist: {missing_assets}")
    mapping = yaml.safe_load((PACKAGE / "docs/reports/notebook_tasks.yaml").read_text(encoding="utf-8"))["notebooks"]
    absent = missing_refs(items)
    if absent:
        problems.append(f"refs not fetched in this clone: {absent}; run `python tools/weekly_status.py fetch {args.stamp}`")
    else:
        inventory = notebook_inventory(items)
        found = set(inventory["sources"]) | {s for run in inventory["proofs"] for s in run["stages"]}
        unmapped = sorted(found - set(mapping))
        if unmapped:
            problems.append(f"notebooks without task cards in docs/reports/notebook_tasks.yaml: {unmapped}")
    bad_cards = sorted({c for cards in mapping.values() for c in cards if not card_pattern.match(c)})
    if bad_cards:
        problems.append(f"notebook_tasks.yaml cards that are not plan card ids: {bad_cards}")
    unlocated = [r["id"] for r in items.get("handoffs", []) if not r.get("location")]
    if unlocated:
        problems.append(f"handoff rows without a published or planned location: {unlocated}")
    bad_handoff = [r["id"] for r in items.get("handoffs", []) if r.get("handoff") not in HANDOFF_VALUES]
    if bad_handoff:
        problems.append(f"handoff rows without Yes, No or Partially: {bad_handoff}")
    bad_track = [r["id"] for r in items["next_week"] if r["on_track"] not in STATUS_CLASS]
    if bad_track:
        problems.append(f"next_week rows without GREEN, YELLOW or RED: {bad_track}")
    untasked = [r["id"] for s in TABLE_SECTIONS for r in items.get(s, []) if not r.get("cards")]
    if untasked:
        problems.append(f"table rows with no task card (every row of this week, next week, the task table, handoffs and the risk history needs `cards`): {untasked}")
    malformed = sorted({c for s in TABLE_SECTIONS for r in items.get(s, []) for c in r.get("cards", []) if not card_pattern.match(c)})
    if malformed:
        problems.append(f"task cards that are not plan card ids: {malformed}")
    unassigned = [r["id"] for s in SECTIONS for r in items.get(s, []) if not r.get("assigned")]
    if unassigned:
        problems.append(f"rows with no assignee: {unassigned}")
    members = set(items["members"])
    strangers = sorted({p for s in SECTIONS for r in items.get(s, []) for p in ([r["assigned"]] if isinstance(r.get("assigned"), str) else r.get("assigned", [])) if p not in members})
    if strangers:
        problems.append(f"assignees not in members: {strangers}")
    open_ids = {r["id"] for r in items["open_items"] if r.get("status", "open") == "open"}
    linked = {r.get("open_item") for r in items["risks"] if r.get("status", "open") == "open"}
    orphans = sorted(i for i in linked - open_ids if i)
    if orphans:
        problems.append(f"open risks point at open items that are not open: {orphans}")
    for row in items["open_items"]:
        if row.get("status", "open") == "open":
            missing_steps = [p for p in row["assigned"] if p not in row["steps"]]
            if missing_steps:
                problems.append(f"{row['id']} assigns {missing_steps} without steps")
    generated = render_blocks(items)
    for match in BLOCK.finditer(text):
        if match.group("name") in generated and match.group("body") != generated[match.group("name")]:
            problems.append(f"table block {match.group('name')} differs from items.yaml; run render")
    for token in ("TODO", "TBD", "lorem", "XXX"):
        if token in text:
            problems.append(f"placeholder token {token} in {md.name}")
    for problem in problems:
        print(f"[CHECK] FAIL {problem}", flush=True)
    print(f"[CHECK] {'PASS' if not problems else 'FAIL'} report={md.name} problems={len(problems)}", flush=True)
    return 1 if problems else 0


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, helptext in (("render", "write tables, open items and changes from items.yaml"), ("pdf", "print the report PDF"), ("check", "validate the report against its limits and items file")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("stamp", help="week stamp, the assets folder name, for example 2026-09-24")
    p = sub.add_parser("fetch", help="fetch canonical main and the week's notebook request heads into refs/weekly/")
    p.add_argument("stamp")
    p = sub.add_parser("init", help="start a week from the previous week's items")
    p.add_argument("stamp")
    p.add_argument("--previous", required=True, help="previous week stamp")
    p = sub.add_parser("collect", help="digest the week's decisions, agent logs, merged requests and assets")
    p.add_argument("stamp")
    p.add_argument("--since", required=True, help="first day of the window, inclusive")
    p.add_argument("--until", help="last day of the window, inclusive; default the report date")
    args = parser.parse_args()
    return {"render": cmd_render, "pdf": cmd_pdf, "check": cmd_check, "init": cmd_init, "collect": cmd_collect, "fetch": cmd_fetch}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
