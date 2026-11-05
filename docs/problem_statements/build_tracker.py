#!/usr/bin/env python3
"""Validate the problem statement tracker and render its document, table, weekly snapshot and change list."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def digest(path: Path) -> str:
    """SHA-256 of one file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    """Write a text file through a temporary sibling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def as_date(value: object) -> date | None:
    """A YAML date or ISO string as a date."""
    if value in (None, ""):
        return None
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def short(value: date | None) -> str:
    """A date as the reports print it, for example Nov 06."""
    return value.strftime("%b %d") if value else "none"


def card_owners(alignment: Path) -> dict[str, str]:
    """Owner named on each task card of the alignment document, read from the line after the card heading."""
    owners: dict[str, str] = {}
    if not alignment.is_file():
        print(f"[CARDS] {alignment} not readable; owners come from the tracker only", flush=True)
        return owners
    lines = alignment.read_text(encoding="utf-8").splitlines()
    heading = re.compile(r"^#{3,6}\s+((?:G[1-3]|X)-\d{2}S?)\b")
    owner_line = re.compile(r"^- \*\*(Owner[^*]*):\*\*\s*(.*)$")
    for index, line in enumerate(lines):
        match = heading.match(line)
        if not match:
            continue
        for following in lines[index + 1:index + 6]:
            found = owner_line.match(following.strip())
            if found:
                label, text = found.groups()
                text = re.split(r"\.\s+\*\*|\.$", text)[0]
                if "reviewer" in label.lower():
                    text = text.split(" / ")[0]
                owners[match.group(1)] = text.strip().rstrip(".")
                break
    print(f"[CARDS] {len(owners)} card owners read from {alignment}", flush=True)
    return owners


def all_items(tracker: dict) -> list[tuple[str, str, str, dict]]:
    """Every item with its group id, group name and section title."""
    rows = []
    for group in tracker["groups"]:
        for section in group["sections"]:
            rows += [(group["id"], group["name"], section["title"], item) for item in section["items"]]
    rows += [("project", "Whole Project", "Final Proposal Artifacts", item) for item in tracker.get("project", [])]
    return rows


def validate(tracker: dict, owners: dict[str, str]) -> list[str]:
    """Problems that make the tracker untrustworthy: unknown statuses, missing evidence, past-due items not marked delayed, private paths."""
    problems: list[str] = []
    statuses = set(tracker["statuses"])
    as_of = as_date(tracker["as_of"])
    private = re.compile(knob("TRACKER_PRIVATE_PATTERN", r"^/(home|data/scratch2?)/[^/]+(/|$)"))
    card = re.compile(knob("TRACKER_CARD_PATTERN", r"^(G[1-3]|X)-\d{2}S?$"))
    sources = {s["id"] for s in tracker["sources"]}
    legacy_file = Path(knob("TRACKER_LEGACY_PATHS", "/data/shared/assets/LEGACY_PATHS.csv"))
    # a published file never cites a legacy alias, so the tracker refuses one before the publisher does
    legacy = sorted({f"/data/shared/assets/{r['old_path'].lstrip('.')}" for r in csv.DictReader(legacy_file.open(encoding="utf-8"))}, key=len, reverse=True) if legacy_file.is_file() else []
    seen: set[str] = set()
    for _, _, _, item in all_items(tracker):
        iid = item.get("id", "?")
        if iid in seen:
            problems.append(f"{iid}: duplicate id")
        seen.add(iid)
        for field in ("kind", "source", "text", "status", "answer"):
            if not str(item.get(field, "")).strip():
                problems.append(f"{iid}: missing {field}")
        if item.get("status") not in statuses:
            problems.append(f"{iid}: status {item.get('status')!r} not in {sorted(statuses)}")
        source_id = str(item.get("source", "")).split(",")[0].strip()
        if source_id not in sources and not source_id.startswith(("mission brief", "project alignment")):
            problems.append(f"{iid}: source {source_id!r} is neither an archived submission nor the mission brief or alignment document")
        due = as_date(item.get("due"))
        if item.get("status") == "met" and not item.get("evidence"):
            problems.append(f"{iid}: met without evidence")
        if item.get("status") == "delayed" and not due:
            problems.append(f"{iid}: delayed without the due date it missed")
        if due and as_of and due < as_of and item.get("status") not in ("met", "delayed"):
            problems.append(f"{iid}: due {due} has passed but status is {item.get('status')}; mark it delayed or met")
        if item.get("status") not in ("met",) and not (item.get("next") or item.get("missing")):
            problems.append(f"{iid}: open item without a next step")
        for c in item.get("cards", []) or []:
            if not card.match(str(c)):
                problems.append(f"{iid}: card {c!r} does not look like a task card id")
            elif owners and str(c) not in owners:
                problems.append(f"{iid}: card {c} not found in the alignment document")
        prose = " ".join(str(v) for v in [item.get(k, "") for k in ("text", "answer", "missing", "next")] + [e.get("shows", "") for e in item.get("evidence", []) or []])
        cited = [alias for alias in legacy if re.search(re.escape(alias) + r"(?![\w.-])", prose)]
        if cited:
            problems.append(f"{iid}: cites the legacy alias {cited[0]}; name the versioned release instead")
        for ev in item.get("evidence", []) or []:
            path = str(ev.get("path", ""))
            if not path:
                problems.append(f"{iid}: evidence entry without a path")
            elif private.match(path):
                problems.append(f"{iid}: evidence {path} is a private path; cite the sealed or published copy")
            elif not Path(path).exists():
                problems.append(f"{iid}: evidence {path} does not exist")
    return problems


QUESTION_KINDS = ("problem_statement", "research_question", "subproblem", "hypothesis")


def credits() -> dict[str, float]:
    """Share of an item counted as done for each status, from TRACKER_CREDIT."""
    spec = knob("TRACKER_CREDIT", "met=1,partial=0.5,in_progress=0.25,delayed=0.25,planned=0,not_started=0,missing=0")
    return {k: float(v) for k, v in (pair.split("=") for pair in spec.split(","))}


def completion(statuses: dict[str, str], kinds: dict[str, str], groups: dict[str, str]) -> dict[str, dict]:
    """Per group: weighted completion, the share fully met, and the split between questions and criteria, over the items that count."""
    credit = credits()
    excluded = set(knob("TRACKER_COMPLETION_EXCLUDE_KINDS", "delay,risk").split(","))
    out: dict[str, dict] = {}
    for gid in dict.fromkeys(groups.values()):
        ids = [i for i, g in groups.items() if g == gid and kinds.get(i) not in excluded and i in statuses]
        if not ids:
            continue

        def share(subset: list[str]) -> float | None:
            return round(100 * sum(credit[statuses[i]] for i in subset) / len(subset), 1) if subset else None

        questions = [i for i in ids if kinds[i] in QUESTION_KINDS]
        criteria = [i for i in ids if kinds[i] not in QUESTION_KINDS]
        out[gid] = {"items": len(ids), "complete_pct": share(ids), "met_pct": round(100 * sum(statuses[i] == "met" for i in ids) / len(ids), 1),
                    "questions_pct": share(questions), "questions": len(questions), "criteria_pct": share(criteria), "criteria": len(criteria),
                    "delayed": sum(statuses[i] == "delayed" for i in ids)}
    return out


def owner_of(item: dict, owners: dict[str, str]) -> str:
    """The item's own owner, else the owners of its task cards."""
    if item.get("owner"):
        return str(item["owner"])
    names: list[str] = []
    for c in item.get("cards", []) or []:
        name = owners.get(str(c))
        if name and name not in names:
            names.append(name)
    return ", ".join(names) or "unassigned"


def rows_for(tracker: dict, owners: dict[str, str]) -> list[dict]:
    """One flat row per item for the table and the snapshot."""
    as_of = as_date(tracker["as_of"])
    credit = credits()
    excluded = set(knob("TRACKER_COMPLETION_EXCLUDE_KINDS", "delay,risk").split(","))
    rows = []
    for gid, gname, section, item in all_items(tracker):
        due = as_date(item.get("due"))
        late = (as_of - due).days if item["status"] == "delayed" and due else ""
        rows.append({
            "group": gid, "group_name": gname, "section": section, "id": item["id"], "kind": item["kind"], "status": item["status"],
            "credit": "" if item["kind"] in excluded else credit[item["status"]],
            "due": due.isoformat() if due else "", "days_late": late, "owner": owner_of(item, owners), "cards": " ".join(map(str, item.get("cards", []) or [])),
            "text": " ".join(str(item["text"]).split()), "answer": " ".join(str(item["answer"]).split()),
            "missing": " ".join(str(item.get("missing", "")).split()), "next": " ".join(str(item.get("next", "")).split()),
            "evidence": " | ".join(f"{e['path']} ({e.get('shows', '')})" for e in item.get("evidence", []) or []), "source": item["source"],
        })
    return rows


def to_csv(rows: list[dict], fields: list[str]) -> str:
    """Rows as CSV text."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def previous_snapshot(history: Path, as_of: date) -> tuple[date | None, dict[str, dict]]:
    """The latest snapshot older than this week, keyed by item id."""
    older = sorted(p for p in history.glob("*.csv") if p.stem < as_of.isoformat())
    if not older:
        return None, {}
    with older[-1].open(encoding="utf-8") as handle:
        return date.fromisoformat(older[-1].stem), {r["id"]: r for r in csv.DictReader(handle)}


def anchor(title: str) -> str:
    """GitHub-style heading anchor."""
    return re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")


def render(tracker: dict, rows: list[dict], sources: list[dict], changes: list[str], previous: date | None, done: dict, done_before: dict) -> str:
    """The tracker document in the project's markdown conventions."""
    as_of = as_date(tracker["as_of"])
    by_id = {r["id"]: r for r in rows}
    order = list(tracker["statuses"])
    sections = [("1. How To Read This Tracker", None), ("2. Where Each Group Stands", None)]
    groups = tracker["groups"]
    for n, g in enumerate(groups, start=3):
        sections.append((f"{n}. {g['name'].split(', ', 1)[1].replace(' and ', ' And ')}", g))
    base = 3 + len(groups)
    sections += [(f"{base}. Whole Project Deliverables", "project"), (f"{base + 1}. Dated Steps Past Due", "delays"), (f"{base + 2}. Changes Since The Last Snapshot", "changes"), (f"{base + 3}. Archived Submissions", "sources")]
    out = [f"# {tracker['title']}", "", f"Status as of {as_of:%B} {as_of.day}, {as_of.year}. The benchmark freeze is {as_date(tracker['freeze']):%B} {as_date(tracker['freeze']).day} and final delivery is {as_date(tracker['final_delivery']):%B} {as_date(tracker['final_delivery']).day}. Generated from `tracker.yaml` by `build_tracker.py`; edit the YAML, never this page.", "", "## Contents", ""]
    out += [f"- [{title}](#{anchor(title)})" for title, _ in sections] + [""]

    def item_block(r: dict) -> list[str]:
        late = f", {r['days_late']} days late" if r["days_late"] != "" else ""
        lines = [f"- **{r['id']} ({r['status'].replace('_', ' ')}{late}):** {r['text']}", f"  - **Where it stands:** {r['answer']}"]
        if r["evidence"]:
            lines.append("  - **Evidence:** " + "; ".join(f"`{e.split(' (')[0]}` ({e.split(' (', 1)[1]}" for e in r["evidence"].split(" | ")))
        if r["missing"]:
            lines.append(f"  - **Missing:** {r['missing']}")
        if r["next"]:
            lines.append(f"  - **Next:** {r['next']} Due {short(as_date(r['due'] or None))}; owner {r['owner']}; cards {r['cards'] or 'none'}.")
        return lines

    for title, kind in sections:
        out += [f"## {title}", ""]
        if title.startswith("1."):
            out += [tracker["purpose"].strip(), ""] + [f"- **{k.replace('_', ' ').title()}:** {v}" for k, v in tracker["statuses"].items()] + [""]
        elif title.startswith("2."):
            credit = credits()
            excluded = knob("TRACKER_COMPLETION_EXCLUDE_KINDS", "delay,risk").replace(",", " and ")
            out += ["Completion counts each tracked item by its status: " + ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in credit.items()) + f" of an item. Items of kind {excluded} are listed but not counted, because they restate a dated step or a risk of an item already counted. Fully met is the share of counted items whose status is met; what is left is 100 percent minus completion.", ""]
            for g in [*groups, {"id": "project", "name": "Whole project"}]:
                c = done.get(g["id"])
                if not c:
                    continue
                trend = ""
                if g["id"] in done_before:
                    delta = c["complete_pct"] - done_before[g["id"]]["complete_pct"]
                    trend = f" ({delta:+.1f} points since {previous:%b} {previous.day})"
                split = f"; questions {c['questions_pct']:.0f} percent of {c['questions']}" if c["questions"] else ""
                out.append(f"- **{g['name']}:** {c['complete_pct']:.0f} percent complete{trend}, {c['met_pct']:.0f} percent of {c['items']} items fully met, {100 - c['complete_pct']:.0f} percent left{split}; criteria and deliverables {c['criteria_pct']:.0f} percent of {c['criteria']}; {c['delayed']} of them delayed.")
            out.append("")
            for g in [*groups, {"id": "project", "name": "Whole project"}]:
                counts = {s: sum(1 for r in rows if r["group"] == g["id"] and r["status"] == s) for s in order}
                total = sum(counts.values())
                out.append(f"- **{g['name']}, every listed item:** {total}; " + ", ".join(f"{counts[s]} {s.replace('_', ' ')}" for s in order if counts[s]) + ".")
            out.append("")
            for g in groups:
                head = next((by_id[i["id"]] for s in g["sections"] for i in s["items"] if i["kind"] == "problem_statement"), None)
                if head:
                    out.append(f"- **{g['name']}, problem statement ({head['status'].replace('_', ' ')}):** {head['answer']}")
            out.append("")
        elif isinstance(kind, dict):
            for m, section in enumerate(kind["sections"], start=1):
                out += [f"### {title.split('.')[0]}.{m} {section['title']}", ""]
                for item in section["items"]:
                    out += item_block(by_id[item["id"]])
                out.append("")
        elif kind == "project":
            for item in tracker.get("project", []):
                out += item_block(by_id[item["id"]])
            out.append("")
        elif kind == "delays":
            late = sorted((r for r in rows if r["status"] == "delayed"), key=lambda r: -int(r["days_late"] or 0))
            out += [f"- **{r['id']} ({r['days_late']} days, due {short(as_date(r['due']))}):** {r['text']} Owner {r['owner']}." for r in late] + [""]
        elif kind == "changes":
            if previous is None:
                out += ["First snapshot; later snapshots list every status, due date or owner that changed against this one.", ""]
            else:
                out += [f"Against the snapshot of {previous:%B} {previous.day}:", ""] + (changes or ["- **No changes.**"]) + [""]
        elif kind == "sources":
            out += [f"- **{s['title']}:** `{s['file']}`, {s['bytes']:,} bytes, sha256 `{s['sha256']}`." for s in sources] + [""]
    return "\n".join(out)


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "build"], help="check validates only; build also writes the document, table, sources and snapshot")
    parser.add_argument("--tracker", type=Path, default=HERE / "tracker.yaml")
    args = parser.parse_args()
    started = datetime.now(UTC)
    tracker = yaml.safe_load(args.tracker.read_text(encoding="utf-8"))
    print(f"[TRACKER] {args.tracker} sha256={digest(args.tracker)[:12]} as_of={tracker['as_of']} items={len(all_items(tracker))}", flush=True)
    owners = card_owners(Path(knob("TRACKER_ALIGNMENT", "/data/shared/docs/project_alignment.md")))
    problems = validate(tracker, owners)
    for p in problems:
        print(f"[PROBLEM] {p}", flush=True)
    if problems:
        print(f"[TRACKER] FAIL problems={len(problems)}", flush=True)
        return 1
    rows = rows_for(tracker, owners)
    counts = {g: {s: sum(1 for r in rows if r["group"] == g and r["status"] == s) for s in tracker["statuses"]} for g in sorted({r["group"] for r in rows})}
    print(f"[TRACKER] PASS {json.dumps(counts)}", flush=True)
    if args.command == "check":
        return 0
    folder = args.tracker.parent
    sources = []
    for s in tracker["sources"]:
        path = folder / s["file"]
        if not path.is_file():
            print(f"[TRACKER] FAIL archived submission {path} missing", flush=True)
            return 1
        sources.append({**s, "bytes": path.stat().st_size, "sha256": digest(path)})
    as_of = as_date(tracker["as_of"])
    previous, before = previous_snapshot(folder / "history", as_of)
    changes = []
    for r in rows:
        old = before.get(r["id"])
        if previous is None:
            continue
        if old is None:
            changes.append(f"- **{r['id']}:** new item, {r['status'].replace('_', ' ')}.")
            continue
        moved = [f"{k} {old[k] or 'none'} to {r[k] or 'none'}" for k in ("status", "due", "owner") if str(old.get(k, "")) != str(r[k])]
        if moved:
            changes.append(f"- **{r['id']}:** " + "; ".join(moved) + ".")
    changes += [f"- **{i}:** removed." for i in before if i not in {r["id"] for r in rows}]
    kinds = {r["id"]: r["kind"] for r in rows}
    done = completion({r["id"]: r["status"] for r in rows}, kinds, {r["id"]: r["group"] for r in rows})
    done_before = completion({i: r["status"] for i, r in before.items()}, kinds, {i: r["group"] for i, r in before.items()}) if before else {}
    print("[TRACKER] completion " + " ".join(f"{g}={c['complete_pct']:.1f}% met={c['met_pct']:.1f}%" for g, c in done.items()), flush=True)
    fields = ["group", "section", "id", "kind", "status", "credit", "due", "days_late", "owner", "cards", "text", "answer", "missing", "next", "evidence", "source"]
    atomic_write(folder / "problem_statement_tracker.csv", to_csv(rows, fields))
    atomic_write(folder / "history" / f"{as_of.isoformat()}.csv", to_csv(rows, ["id", "group", "status", "due", "days_late", "owner"]))
    atomic_write(folder / "submissions" / "SOURCES.csv", to_csv(sources, ["id", "group", "title", "file", "bytes", "sha256"]))
    atomic_write(folder / "problem_statement_tracker.md", render(tracker, rows, sources, changes, previous, done, done_before))
    summary = {"schema": "jwst-problem-statement-summary-v1", "as_of": as_of.isoformat(), "tracker_sha256": digest(args.tracker), "counts": counts, "completion": done, "credit": credits(), "delayed": [r["id"] for r in rows if r["status"] == "delayed"], "changes_since": previous.isoformat() if previous else None, "changes": len(changes), "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    atomic_write(folder / "summary.json", json.dumps(summary, indent=1) + "\n")
    print(f"[TRACKER] wrote problem_statement_tracker.md, problem_statement_tracker.csv, history/{as_of.isoformat()}.csv, submissions/SOURCES.csv, summary.json; changes={len(changes)} since={previous}; elapsed_s={(datetime.now(UTC) - started).total_seconds():.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
