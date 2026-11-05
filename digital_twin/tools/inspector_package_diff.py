#!/usr/bin/env python3
"""Field-level difference between two published inspector packages, written into an allocated attempt root."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import yaml


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


FILES = tuple(knob("DT_INSPECTOR_DIFF_FILES", "inspector_spec.yaml,engineering.json,frame_graph.json,semantic_labels.json").split(","))
CONSUMER_REFERENCE = knob("DT_INSPECTOR_DIFF_CONSUMER_REFERENCE", "")
CONSUMER_PREFIX = knob("DT_INSPECTOR_DIFF_CONSUMER_PREFIX", "spec")


def sha256(path: Path) -> str:
    """Digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    """Parse a YAML or JSON package file."""
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text) if path.suffix in (".yaml", ".yml") else json.loads(text)


def flatten(value, prefix: str = "") -> dict[str, object]:
    """Map every leaf to a dotted path; lists index by position."""
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for key in value:
            out.update(flatten(value[key], f"{prefix}.{key}" if prefix else str(key)))
        return out
    if isinstance(value, list):
        out = {}
        for index, item in enumerate(value):
            out.update(flatten(item, f"{prefix}[{index}]"))
        return out if value else {prefix: []}
    return {prefix: value}


def compare(old: dict[str, object], new: dict[str, object]) -> list[dict[str, str]]:
    """Rows for every added, removed and changed leaf."""
    rows = []
    for path in sorted(set(old) | set(new)):
        if path not in new:
            rows.append({"path": path, "change": "removed", "old": json.dumps(old[path]), "new": ""})
        elif path not in old:
            rows.append({"path": path, "change": "added", "old": "", "new": json.dumps(new[path])})
        elif old[path] != new[path]:
            rows.append({"path": path, "change": "changed", "old": json.dumps(old[path]), "new": json.dumps(new[path])})
    return rows


def main() -> int:
    """Diff the named files of two package roots and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True, help="earlier published package root")
    parser.add_argument("--new", type=Path, required=True, help="current published package root")
    parser.add_argument("--attempt", type=Path, required=True, help="allocated attempt root")
    args = parser.parse_args()
    if not (args.attempt / "attempt.json").is_file():
        raise SystemExit(f"not an allocated attempt root: {args.attempt}")
    out = args.attempt / "outputs" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"[DIFF start] old={args.old} new={args.new} files={','.join(FILES)} out={out}", flush=True)

    packages = {}
    for role, root in (("old", args.old), ("new", args.new)):
        record = json.loads((root / "PUBLICATION.json").read_text(encoding="utf-8"))
        packages[role] = {
            "root": str(root),
            "request_id": record["request_id"],
            "manifest_sha256": record["manifest_sha256"],
            "files": record["files"],
            "published_utc": record["published_utc"],
            "file_sha256": {name: sha256(root / name) for name in FILES},
        }
        print(f"[DIFF package] role={role} request={record['request_id']} manifest={record['manifest_sha256'][:12]} files={record['files']}", flush=True)

    rows, summary = [], {}
    for name in FILES:
        old_tree, new_tree = flatten(load(args.old / name)), flatten(load(args.new / name))
        file_rows = compare(old_tree, new_tree)
        for row in file_rows:
            row["file"] = name
        rows.extend(file_rows)
        counts = {kind: sum(1 for r in file_rows if r["change"] == kind) for kind in ("changed", "added", "removed")}
        summary[name] = {"leaves_old": len(old_tree), "leaves_new": len(new_tree), **counts, "identical_bytes": packages["old"]["file_sha256"][name] == packages["new"]["file_sha256"][name]}
        print(f"[DIFF file] {name} leaves {len(old_tree)} -> {len(new_tree)} changed={counts['changed']} added={counts['added']} removed={counts['removed']}", flush=True)

    consumer = None
    if CONSUMER_REFERENCE:
        reference = json.loads(Path(CONSUMER_REFERENCE).read_text(encoding="utf-8"))
        used = flatten(reference.get(CONSUMER_PREFIX, {}))
        spec_rows = {r["path"]: r for r in rows if r["file"] == "inspector_spec.yaml"}
        touched = [spec_rows[p] for p in sorted(used) if p in spec_rows]
        absent = sorted(p for p in used if p not in flatten(load(args.new / "inspector_spec.yaml")))
        consumer = {
            "reference": CONSUMER_REFERENCE,
            "reference_sha256": sha256(Path(CONSUMER_REFERENCE)),
            "pinned_source_sha256": reference.get("source_sha256"),
            "pinned_matches_old": reference.get("source_sha256") == packages["old"]["file_sha256"].get("inspector_spec.yaml"),
            "pinned_matches_new": reference.get("source_sha256") == packages["new"]["file_sha256"].get("inspector_spec.yaml"),
            "fields_read": len(used),
            "fields_changed": [r["path"] for r in touched if r["change"] == "changed"],
            "fields_missing_in_new": absent,
        }
        print(f"[DIFF consumer] reference={CONSUMER_REFERENCE} fields_read={len(used)} changed={len(consumer['fields_changed'])} missing_in_new={len(absent)} pinned_matches_old={consumer['pinned_matches_old']}", flush=True)

    with (out / "inspector_diff.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "path", "change", "old", "new"])
        writer.writeheader()
        writer.writerows(rows)
    report = {"schema": "inspector-package-diff-v1", "packages": packages, "summary": summary, "consumer": consumer, "rows": len(rows), "elapsed_s": round(time.time() - started, 3)}
    tmp = out / "inspector_diff.json.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out / "inspector_diff.json")
    print(f"[DIFF done] rows={len(rows)} report={out / 'inspector_diff.json'} csv={out / 'inspector_diff.csv'} elapsed_s={report['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
