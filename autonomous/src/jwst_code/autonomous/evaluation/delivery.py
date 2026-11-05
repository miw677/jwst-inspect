"""A self-describing results folder for another group's people and agents (Group 3, 2026-11-04).

One delivery is one folder holding tables (CSV), figures (PNG or SVG) and four files that explain them without
the reader knowing our code: README.md in plain words, DELIVERY.json (schema, inventory, provenance), one
<table>.columns.json per table (the meaning and unit of every column) and MANIFEST.sha256 (sha256sum format, every
file but itself). The writer refuses a column dictionary that does not name every column of its table, so a table
cannot ship undocumented. Standard library only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

SCHEMA = "group3-delivery-v1"
MANIFEST = "MANIFEST.sha256"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows: list[dict], columns: list[str]) -> Path:
    """Write rows with a fixed column order; None becomes an empty cell."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})
    return path


def write_delivery(folder, *, title: str, summary: list[str], tables: dict, figures: list, provenance: dict,
                   notes: list[str] = ()) -> dict:
    """Write README.md, DELIVERY.json, the column dictionaries and MANIFEST.sha256 for a folder already holding its files.

    tables: {relative csv path: {column name: meaning}}; every column of the CSV must be named, nothing more.
    figures: relative paths of images already written. provenance: free-form facts (inputs with hashes, code head, time).
    Returns the inventory written to DELIVERY.json.
    """
    folder = Path(folder)
    inventory = {"schema": SCHEMA, "title": title, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "summary": list(summary), "tables": {}, "figures": list(figures), "provenance": provenance,
                 "notes": list(notes)}
    for relative, columns in tables.items():
        path = folder / relative
        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        missing = [c for c in header if c not in columns]
        extra = [c for c in columns if c not in header]
        if missing or extra:
            raise ValueError(f"{relative}: column dictionary must name every column once; missing {missing}, extra {extra}")
        with path.open(newline="", encoding="utf-8") as f:
            rows = sum(1 for _ in f) - 1
        dictionary = folder / (relative[:-4] + ".columns.json" if relative.endswith(".csv") else relative + ".columns.json")
        dictionary.write_text(json.dumps({c: columns[c] for c in header}, indent=1) + "\n", encoding="utf-8")
        inventory["tables"][relative] = {"rows": rows, "columns": header, "dictionary": dictionary.relative_to(folder).as_posix()}
    for relative in figures:
        if not (folder / relative).is_file():
            raise FileNotFoundError(f"figure listed but absent: {relative}")
    lines = [f"# {title}", "", *summary, ""]
    if inventory["tables"]:
        lines += ["## Tables", ""]
        for relative, info in inventory["tables"].items():
            lines.append(f"- `{relative}` ({info['rows']} rows); every column is explained in `{info['dictionary']}`.")
        lines.append("")
    if figures:
        lines += ["## Figures", "", *[f"- `{f}`" for f in figures], ""]
    if notes:
        lines += ["## Notes", "", *[f"- {n}" for n in notes], ""]
    lines += ["## Provenance", "", "```json", json.dumps(provenance, indent=1, default=str), "```", "",
              f"Machine-readable inventory: `DELIVERY.json` (schema `{SCHEMA}`). Integrity: `{MANIFEST}` "
              "(`sha256sum -c MANIFEST.sha256` from this folder).", ""]
    (folder / "README.md").write_text("\n".join(lines), encoding="utf-8")
    (folder / "DELIVERY.json").write_text(json.dumps(inventory, indent=1, default=str) + "\n", encoding="utf-8")
    manifest = folder / MANIFEST
    entries = sorted(p for p in folder.rglob("*") if p.is_file() and p != manifest)
    manifest.write_text("".join(f"{sha256_file(p)}  {p.relative_to(folder).as_posix()}\n" for p in entries), encoding="utf-8")
    return inventory
