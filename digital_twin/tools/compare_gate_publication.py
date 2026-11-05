#!/usr/bin/env python3
"""Compare a GATE-09 rebuild's staged package with the published version it should reproduce and classify every published file."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

# run ids, config hashes, sealed-record paths and commit pins change with every run without changing what the asset carries
IDENTITY = re.compile(r"\d{8}T\d{6}Z_[a-z0-9_]+|[0-9a-f]{40,64}|/data/groups/digital_twin/records/runs/[^\s\"',]+|git:[0-9a-f]{7,40}")
RENDER_DIRS = ("validation_renders",)
USD_SUFFIXES = (".usda", ".usdc", ".usd")
TEXT_SUFFIXES = (".json", ".csv", ".md", ".usda", ".yaml", ".txt")


def sha256(path: Path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def usd_text(path: Path) -> str:
    """A layer's content as USD text, the same for its text and crate encodings."""
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        raise RuntimeError(f"layer did not open: {path}")
    return layer.ExportToString()


def other_encoding(rebuilt: Path, rel: str) -> Path | None:
    """The rebuilt layer that carries a published USD layer's stem in another USD encoding, if exactly one does."""
    path = Path(rel)
    if path.suffix not in USD_SUFFIXES:
        return None
    found = [rebuilt / path.with_suffix(suffix) for suffix in USD_SUFFIXES if suffix != path.suffix and (rebuilt / path.with_suffix(suffix)).is_file()]
    return found[0] if len(found) == 1 else None


def classify(published: Path, rebuilt: Path, rel: str, digest: str) -> tuple[str, str]:
    """The class of one published file against the rebuild, and the rebuilt path it was compared with."""
    a, b = published / rel, rebuilt / rel
    if not b.is_file():
        twin = other_encoding(rebuilt, rel)
        if twin is not None and usd_text(a) == usd_text(twin):
            return "usd_content_identical_other_encoding", twin.relative_to(rebuilt).as_posix()
        return "missing_in_rebuild", ""
    if sha256(b) == digest:
        return "byte_identical", rel
    if rel.split("/")[0] in RENDER_DIRS:
        return "render_product", rel
    if a.suffix in USD_SUFFIXES and usd_text(a) == usd_text(b):
        return "usd_content_identical", rel
    if a.suffix in TEXT_SUFFIXES:
        masked = [IDENTITY.sub("<id>", p.read_text(errors="replace")) for p in (a, b)]
        return ("identity_only" if masked[0] == masked[1] else "changed"), rel
    return "changed", rel


def compare(published: Path, rebuilt: Path) -> tuple[list[dict], dict]:
    """Classify every file of the published manifest against the rebuild and summarise."""
    manifest = {row["path"]: row["sha256"] for row in csv.DictReader((published / "PUBLICATION_MANIFEST.csv").open())}
    print(f"[compare start] published={published} files={len(manifest)} rebuilt={rebuilt}", flush=True)
    rows = []
    for rel, digest in sorted(manifest.items()):
        kind, against = classify(published, rebuilt, rel, digest)
        rows.append({"path": rel, "kind": kind, "compared_with": against, "published_sha256": digest, "rebuilt_sha256": sha256(rebuilt / against) if against else ""})
    paired = {row["compared_with"] for row in rows if row["compared_with"]}
    extra = sorted(p.relative_to(rebuilt).as_posix() for p in rebuilt.rglob("*") if p.is_file() and p.relative_to(rebuilt).as_posix() not in manifest and p.relative_to(rebuilt).as_posix() not in paired)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["kind"]] = counts.get(row["kind"], 0) + 1
    summary = {"published": str(published), "rebuilt": str(rebuilt), "files": len(rows), "counts": counts, "changed": [row["path"] for row in rows if row["kind"] == "changed"], "missing_in_rebuild": [row["path"] for row in rows if row["kind"] == "missing_in_rebuild"], "other_encoding": {row["path"]: row["compared_with"] for row in rows if row["kind"] == "usd_content_identical_other_encoding"}, "extra_in_rebuild": extra, "identity_rule": IDENTITY.pattern, "render_dirs": list(RENDER_DIRS)}
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", required=True, type=Path, help="published version folder")
    parser.add_argument("--rebuilt", required=True, type=Path, help="the gate's staged package of the same version")
    parser.add_argument("--out", required=True, type=Path, help="folder for comparison.csv and summary.json")
    args = parser.parse_args()
    rows, summary = compare(args.published, args.rebuilt)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "comparison.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[compare done] counts={summary['counts']} changed={summary['changed']} other_encoding={summary['other_encoding']} extra={len(summary['extra_in_rebuild'])} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
