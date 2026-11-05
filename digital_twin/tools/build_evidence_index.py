#!/usr/bin/env python3
"""Build the Group 1 evidence index (G1-28): every task card of the plan with its current status line, the evidence the card map names, a digest of each item taken at build time, and the licence disposition the release provenance records.

The map (`config/evidence/task_card_map.yaml`) names locations only. Titles and status lines are read from the plan, digests from the files, licences from each target's `release_provenance.yaml`; nothing in the index is typed by hand. A mapped path that is absent fails the build unless the map says why: an open request branch that carries it, or a stated reason it does not exist yet.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MAP_SCHEMA = "group1-evidence-map-v1"
MANIFEST_NAMES = ("manifest.json", "PUBLICATION.json", "seal.json", "PUBLICATION_MANIFEST.csv", "asset_manifest.csv", "capture_report.json")
CARD_HEADING = re.compile(r"^### (G1-\d+S?) (.+?)\s*$")
FIELDS = ("card", "title", "kind", "location", "state", "digest_kind", "digest", "size", "note", "pending_branch")


def roots() -> dict[str, Path]:
    """Location prefixes a map path may start with; each is an environment knob with a documented default."""
    return {
        "package": Path(os.environ.get("DT_EVIDENCE_PACKAGE_ROOT", str(PACKAGE_ROOT))),
        "group": Path(os.environ.get("DT_EVIDENCE_GROUP_ROOT", "/data/groups/digital_twin")),
        "shared": Path(os.environ.get("DT_EVIDENCE_SHARED_ROOT", "/data/shared")),
    }


def resolve(location: str, bases: dict[str, Path]) -> Path:
    """A `prefix:relative/path` location as an absolute path; a location that escapes its root is refused."""
    prefix, sep, rest = location.partition(":")
    if not sep or prefix not in bases:
        raise ValueError(f"location {location!r} must start with one of {sorted(bases)} followed by a colon")
    base = bases[prefix].resolve()
    path = (base / rest).resolve()
    if path != base and base not in path.parents:
        raise ValueError(f"location {location!r} escapes its root {base}")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest(path: Path) -> tuple[str, str, str]:
    """Digest kind, digest and size of one evidence item: a file hashes its bytes; a directory hashes its own manifest when it carries one, otherwise a sorted listing of relative paths, sizes and file digests."""
    if path.is_file():
        return "sha256", sha256_file(path), f"{path.stat().st_size} bytes"
    for name in MANIFEST_NAMES:
        if (path / name).is_file():
            files = sum(1 for p in path.rglob("*") if p.is_file())
            return f"manifest:{name}", sha256_file(path / name), f"{files} files"
    listing = sorted((p.relative_to(path).as_posix(), p.stat().st_size, sha256_file(p)) for p in path.rglob("*") if p.is_file())
    body = "".join(f"{rel}\t{size}\t{sha}\n" for rel, size, sha in listing)
    return "listing", hashlib.sha256(body.encode()).hexdigest(), f"{len(listing)} files"


def clause(text: str) -> str:
    """The leading clause of a status line: up to the first semicolon, colon or sentence end."""
    return text.split(";")[0].split(": ")[0].split(". ")[0].rstrip(".")


def plan_cards(plan: Path) -> dict[str, dict[str, str]]:
    """Every card heading of the plan with its title and status: a dated status line when the card carries one, otherwise the first clause of its status or dates line."""
    cards: dict[str, dict[str, str]] = {}
    current = None
    for line in plan.read_text(encoding="utf-8").splitlines():
        match = CARD_HEADING.match(line)
        if match:
            current = match.group(1)
            cards[current] = {"title": match.group(2), "status": "", "dated": ""}
            continue
        if not current:
            continue
        if line.startswith("- **Status on "):
            label, _, text = line[len("- **Status on "):].partition(":**")
            cards[current]["dated"] = f"{clause(text.strip())} (status on {label.strip()})"
        elif not cards[current]["status"] and line.startswith(("- **Status", "- **Dates")):
            cards[current]["status"] = clause(line.split(":**", 1)[1].strip())
    return {card: {"title": meta["title"], "status": meta["dated"] or meta["status"]} for card, meta in cards.items()}


def licence_rows(provenance: list[tuple[str, Path]]) -> list[dict[str, str]]:
    """The licence of every upstream source each release provenance records, with its review state; a supplied-inputs table contributes each file's stated basis."""
    rows = []
    for location, path in provenance:
        if path.suffix == ".csv":
            with path.open(encoding="utf-8") as handle:
                for source in csv.DictReader(handle):
                    rows.append({"provenance": location, "upstream": source["file"], "licence": source.get("basis") or "not recorded", "documented_in": location, "review": "not recorded", "overall": ""})
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        owed = set(data.get("license_review_owed_for") or [])
        for name, source in (data.get("upstream") or {}).items():
            rows.append({"provenance": location, "upstream": name, "licence": str(source.get("license", "not recorded")), "documented_in": str(source.get("license_documented_in", "")), "review": "owed" if name in owed else "none owed", "overall": str(data.get("license_review_status", ""))})
    return rows


def build(map_path: Path, *, bases: dict[str, Path] | None = None) -> dict[str, Any]:
    """Resolve the map against the plan and the filesystem; an unexplained absent item or an unknown card fails the build."""
    bases = bases or roots()
    data = yaml.safe_load(map_path.read_text(encoding="utf-8"))
    if data.get("schema") != MAP_SCHEMA:
        raise ValueError(f"{map_path} is not a {MAP_SCHEMA} map")
    plan = resolve(data["plan"], bases)
    cards = plan_cards(plan)
    mapped = data.get("cards") or {}
    unknown = sorted(set(mapped) - set(cards) - set(data.get("reserved") or {}))
    if unknown:
        raise ValueError(f"the map names cards the plan does not carry: {unknown}")
    unmapped = sorted(set(cards) - set(mapped))
    if unmapped:
        raise ValueError(f"plan cards with no map entry: {unmapped}; map every card, with an empty evidence list and a reason if none exists")
    rows, problems, seen = [], [], set()
    for card in cards:
        entry = mapped[card] or {}
        items = entry.get("evidence") or []
        if not items:
            rows.append({"card": card, "title": cards[card]["title"], "kind": "none", "location": "", "state": "none", "digest_kind": "", "digest": "", "size": "", "note": entry.get("reason", ""), "pending_branch": ""})
            if not entry.get("reason"):
                problems.append(f"{card} has no evidence and no reason")
            continue
        for item in items:
            location = item["path"]
            key = (card, location)
            if key in seen:
                problems.append(f"{card} lists {location} twice")
            seen.add(key)
            path = resolve(location, bases)
            row = {"card": card, "title": cards[card]["title"], "kind": item["kind"], "location": location, "note": item.get("note", ""), "pending_branch": item.get("pending", "")}
            if path.exists() and item.get("pending"):
                problems.append(f"{card} maps {location} as pending on {item['pending']}, but the path exists; the request merged, so remove the pending key")
                continue
            if path.exists():
                kind, value, size = digest(path)
                row.update({"state": "present", "digest_kind": kind, "digest": value, "size": size})
            elif item.get("pending"):
                row.update({"state": "pending_merge", "digest_kind": "", "digest": "", "size": ""})
            elif item.get("absent_because"):
                row.update({"state": "absent", "digest_kind": "", "digest": "", "size": "", "note": f"{row['note']} {item['absent_because']}".strip()})
            else:
                problems.append(f"{card} maps {location}, which does not exist and carries neither a pending branch nor an absence reason")
                continue
            rows.append(row)
    if problems:
        raise ValueError("evidence map problems:\n  " + "\n  ".join(problems))
    reserved = [{"card": card, "reason": reason} for card, reason in (data.get("reserved") or {}).items()]
    licences = licence_rows([(p, resolve(p, bases)) for p in data.get("provenance") or []])
    return {"plan": plan, "cards": cards, "rows": rows, "reserved": reserved, "licences": licences}


def render_csv(index: dict[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in index["rows"]:
        writer.writerow({k: row.get(k, "") for k in FIELDS})
    for item in index["reserved"]:
        writer.writerow({"card": item["card"], "title": "reserved", "kind": "reserved", "state": "reserved", "note": item["reason"]})
    return buffer.getvalue()


def anchor(text: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", text.lower()).replace(" ", "-")


def render_markdown(index: dict[str, Any], *, map_rel: str, command: str) -> str:
    sections = ["Card Status", "Evidence By Card", "Reserved Identities", "Licence Disposition", "Rebuilding The Index"]
    numbered = [f"{i}. {name}" for i, name in enumerate(sections, start=1)]
    lines = [
        "# Group 1 Evidence Index",
        "",
        f"Generated by `tools/build_evidence_index.py` from `{map_rel}` and the plan; do not edit by hand. Titles and status lines come from the plan, digests from the files at build time, licences from each target's release provenance. A directory's digest is its own manifest when it carries one, otherwise a sorted listing of relative paths and sizes. An item still on an open request branch is marked pending with the branch named.",
        "",
        "## Contents",
        "",
        *[f"- [{title}](#{anchor(title)})" for title in numbered],
        "",
        f"## {numbered[0]}",
        "",
    ]
    states: dict[str, dict[str, int]] = {}
    for row in index["rows"]:
        states.setdefault(row["card"], {}).setdefault(row["state"], 0)
        states[row["card"]][row["state"]] += 1
    for card, meta in index["cards"].items():
        counts = ", ".join(f"{state} {n}" for state, n in sorted(states.get(card, {}).items()))
        lines.append(f"- **{card} {meta['title']}:** {meta['status'] or 'no status line'}. Evidence: {counts}.")
    lines += ["", f"## {numbered[1]}", ""]
    for card, meta in index["cards"].items():
        lines.append(f"### {card} {meta['title']}")
        lines.append("")
        for row in (r for r in index["rows"] if r["card"] == card):
            if row["state"] == "none":
                lines.append(f"- **None:** {row['note']}")
                continue
            where = f"`{row['location']}`"
            detail = {"present": f"{row['digest_kind']} `{row['digest'][:16]}`, {row['size']}", "pending_merge": f"pending merge of `{row['pending_branch']}`", "absent": "absent"}[row["state"]]
            note = f" {row['note']}" if row["note"] else ""
            lines.append(f"- **{row['kind']}:** {where}, {detail}.{note}")
        lines.append("")
    lines += [f"## {numbered[2]}", ""]
    lines += [f"- **{item['card']}:** {item['reason']}" for item in index["reserved"]] or ["- **None.**"]
    lines += ["", f"## {numbered[3]}", ""]
    for row in index["licences"]:
        lines.append(f"- **{row['upstream']}** (`{row['provenance']}`): {row['licence']}; review {row['review']}; documented in {row['documented_in'] or 'no source named'}.")
    lines += ["", f"## {numbered[4]}", "", "```", command, "```", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=PACKAGE_ROOT / "config/evidence/task_card_map.yaml")
    parser.add_argument("--out-md", type=Path, default=PACKAGE_ROOT / "docs/handoffs/group1_evidence_index.md")
    parser.add_argument("--out-csv", type=Path, default=PACKAGE_ROOT / "docs/handoffs/group1_evidence_index.csv")
    args = parser.parse_args(argv)
    index = build(args.map)
    map_rel = args.map.resolve().relative_to(PACKAGE_ROOT).as_posix() if PACKAGE_ROOT in args.map.resolve().parents else args.map.as_posix()
    command = "python tools/build_evidence_index.py"
    for path, text in ((args.out_csv, render_csv(index)), (args.out_md, render_markdown(index, map_rel=map_rel, command=command))):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    by_state: dict[str, int] = {}
    for row in index["rows"]:
        by_state[row["state"]] = by_state.get(row["state"], 0) + 1
    print(f"[EVIDENCE] cards={len(index['cards'])} reserved={len(index['reserved'])} items={len(index['rows'])} states={by_state} licences={len(index['licences'])} md={args.out_md} csv={args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
