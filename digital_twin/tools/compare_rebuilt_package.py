#!/usr/bin/env python
"""Compare a rebuilt package with the published version it reproduces, file by file against the published manifest.

A rebuild reproduces a version when every file the published manifest lists is present, apart from the records a
publisher writes at staging, and every file that is not a rendered buffer or a run-bearing record is byte-identical. Rendered buffers and records that carry
the run that wrote them are listed with their state and left to the analysis that owns their tolerance; this
tool never calls differing pixels a failure or a pass. A differing text file is reported with how many lines differ
and the first pair. A deterministic text layer whose every differing line sets one of the declared provenance
attributes, the commit pin or the building attempt's own path, is reported as a provenance difference with its lines
and does not fail the rebuild. Headless and CPU-only: it hashes files and opens no image.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

# suffixes of rendered buffers, compared under the tolerances of the analysis that owns them, never by bytes
RENDERED_SUFFIXES = tuple(s for s in os.environ.get("DT_REPLAY_RENDERED_SUFFIXES", ".png,.npy,.exr,.jpg,.mp4").split(",") if s)
# suffixes of records that may carry the run id, time or path of the run that wrote them
RECORD_SUFFIXES = tuple(s for s in os.environ.get("DT_REPLAY_RECORD_SUFFIXES", ".json,.csv,.md,.yaml").split(",") if s)
# files a publisher writes after the build, absent from any rebuild by design
CUSTODY_FILES = tuple(s for s in os.environ.get("DT_REPLAY_CUSTODY_FILES", "PUBLICATION.json,PUBLICATION_MANIFEST.csv,REPRODUCE.json").split(",") if s)
MANIFEST_NAME = os.environ.get("DT_REPLAY_MANIFEST", "asset_manifest.csv")
HASH_CHUNK_BYTES = int(os.environ.get("DT_REPLAY_HASH_CHUNK_BYTES", str(8 * 2**20)))
# largest differing text file whose lines are compared, and the suffixes read as text
TEXT_DIFF_MAX_BYTES = int(os.environ.get("DT_REPLAY_TEXT_DIFF_MAX_BYTES", str(4 * 2**20)))
TEXT_SUFFIXES = tuple(s for s in os.environ.get("DT_REPLAY_TEXT_SUFFIXES", ".usda,.json,.csv,.md,.yaml,.mdl").split(",") if s)
# USD attributes that record which commit and which attempt built a layer, never what it contains
PROVENANCE_KEYS = tuple(s for s in os.environ.get("DT_REPLAY_PROVENANCE_KEYS", "physics:massBudgetPath,physics:sourceScene").split(",") if s)
# longest stretch of a differing line the report keeps
TEXT_DIFF_LINE_CHARS = int(os.environ.get("DT_REPLAY_TEXT_DIFF_LINE_CHARS", "240"))
# how often the comparison prints its progress
PROGRESS_EVERY = int(os.environ.get("DT_REPLAY_PROGRESS_EVERY", "100"))
STATES = ("identical", "differs", "missing")
KINDS = ("deterministic", "record", "rendered", "custody")


def sha256_file(path: Path) -> str:
    """Digest of one file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(HASH_CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def kind_of(path: str) -> str:
    """Whether a file is a rendered buffer, a run-bearing record, or expected byte for byte."""
    if Path(path).name in CUSTODY_FILES:
        return "custody"
    suffix = Path(path).suffix.lower()
    return "rendered" if suffix in RENDERED_SUFFIXES else "record" if suffix in RECORD_SUFFIXES else "deterministic"


def line_difference(published: Path, rebuilt: Path) -> dict:
    """How many lines of two text files differ, the first differing pair, and whether every differing line is provenance."""
    if published.suffix.lower() not in TEXT_SUFFIXES or max(published.stat().st_size, rebuilt.stat().st_size) > TEXT_DIFF_MAX_BYTES:
        return {}
    ours, theirs = published.read_text(encoding="utf-8", errors="replace").splitlines(), rebuilt.read_text(encoding="utf-8", errors="replace").splitlines()
    # an inserted or removed line shifts every later line, so lines are aligned before they are counted
    changed, first, provenance = 0, None, []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ours, theirs).get_opcodes():
        if tag == "equal":
            continue
        changed += max(i2 - i1, j2 - j1)
        if first is None:
            first = (ours[i1] if i1 < i2 else "", theirs[j1] if j1 < j2 else "")
        provenance.extend(any(key in line for key in PROVENANCE_KEYS) for line in (*ours[i1:i2], *theirs[j1:j2]))
    first = first or ("", "")
    return {"lines_differing": changed, "provenance_only": bool(provenance) and all(provenance), "first_published": first[0].strip()[:TEXT_DIFF_LINE_CHARS], "first_rebuilt": first[1].strip()[:TEXT_DIFF_LINE_CHARS]}


def compare(published: Path, rebuilt: Path) -> dict:
    """Every published manifest row with its state in the rebuild, the files only the rebuild has, and the verdict."""
    manifest = published / MANIFEST_NAME
    table = list(csv.DictReader(manifest.read_text(encoding="utf-8").splitlines()))
    if not table:
        raise ValueError(f"{manifest} lists no file")
    rows = []
    for index, entry in enumerate(table, 1):
        candidate = rebuilt / entry["path"]
        state = "missing" if not candidate.is_file() else "identical" if sha256_file(candidate) == entry["sha256"] else "differs"
        difference = line_difference(published / entry["path"], candidate) if state == "differs" else {}
        rows.append({"path": entry["path"], "role": entry.get("role", ""), "kind": kind_of(entry["path"]), "state": state, "published_sha256": entry["sha256"], "published_bytes": entry.get("bytes", ""), "rebuilt_bytes": candidate.stat().st_size if candidate.is_file() else "",
                     "lines_differing": difference.get("lines_differing", ""), "provenance_only": bool(difference.get("provenance_only")), "first_published": difference.get("first_published", ""), "first_rebuilt": difference.get("first_rebuilt", "")})
        if index % PROGRESS_EVERY == 0 or index == len(table):
            print(f"[REPLAY COMPARE step] files={index}/{len(table)} identical={sum(1 for r in rows if r['state'] == 'identical')} differs={sum(1 for r in rows if r['state'] == 'differs')} missing={sum(1 for r in rows if r['state'] == 'missing')}", flush=True)
    listed = {entry["path"] for entry in table}
    extra = sorted(str(path.relative_to(rebuilt)) for path in rebuilt.rglob("*") if path.is_file() and str(path.relative_to(rebuilt)) not in listed and path.name not in (*CUSTODY_FILES, MANIFEST_NAME))
    counts = {kind: {state: sum(1 for r in rows if r["kind"] == kind and r["state"] == state) for state in STATES} for kind in KINDS}
    missing = [r["path"] for r in rows if r["state"] == "missing" and r["kind"] != "custody"]
    differing = [r for r in rows if r["kind"] == "deterministic" and r["state"] == "differs"]
    broken = [r["path"] for r in differing if not r["provenance_only"]]

    def lines(r: dict) -> dict:
        return {"path": r["path"], "lines_differing": r["lines_differing"], "first_published": r["first_published"], "first_rebuilt": r["first_rebuilt"]}

    return {
        "schema": "dt-replay-comparison-v2", "published": str(published), "rebuilt": str(rebuilt), "manifest": MANIFEST_NAME, "files": len(rows), "counts": counts, "provenance_keys": list(PROVENANCE_KEYS),
        "missing": missing, "deterministic_differing": [lines(r) for r in differing if r["path"] in broken], "provenance_differing": [lines(r) for r in differing if r["provenance_only"]], "extra_in_rebuild": extra,
        "reproduced": not missing and not broken,
        "left_to_owning_analysis": {"rendered_differing": counts["rendered"]["differs"], "record_differing": counts["record"]["differs"]},
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--published", type=Path, required=True, help="the published version directory, by its pinned version path")
    parser.add_argument("--rebuilt", type=Path, required=True, help="the rebuilt package directory")
    parser.add_argument("--out", type=Path, required=True, help="output directory for comparison.json and comparison.csv")
    parser.add_argument("--allow-fail", action="store_true", help="write the reports and exit 0 even when the rebuild is not reproduced")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    print(f"[REPLAY COMPARE start] published={args.published} rebuilt={args.rebuilt} manifest={MANIFEST_NAME} rendered={','.join(RENDERED_SUFFIXES)} records={','.join(RECORD_SUFFIXES)}", flush=True)
    result = compare(args.published, args.rebuilt)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in (("comparison.json", json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2) + "\n"),):
        temporary = args.out / (name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(args.out / name)
    temporary = args.out / "comparison.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    temporary.replace(args.out / "comparison.csv")
    for kind in KINDS:
        print(f"[REPLAY COMPARE kind] kind={kind} identical={result['counts'][kind]['identical']} differs={result['counts'][kind]['differs']} missing={result['counts'][kind]['missing']}", flush=True)
    print(f"[REPLAY COMPARE done] status={'MEASURED' if result['reproduced'] else 'FAILED'} reproduced={result['reproduced']} files={result['files']} missing={len(result['missing'])} deterministic_differing={len(result['deterministic_differing'])} provenance_differing={len(result['provenance_differing'])} extra_in_rebuild={len(result['extra_in_rebuild'])} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0 if result["reproduced"] or args.allow_fail else 1


if __name__ == "__main__":
    sys.exit(main())
