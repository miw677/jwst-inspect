"""Randomized Raster variants (G2_benchmark.raster.randomize) read back as a per-view list of images for training.

A randomized run directory holds report.json (status complete) and randomization_index.jsonl, one row per frame and
variant. read_variants joins any number of such runs into {physical_view_id: [variant, ...]}, the view id being the
dataset's '<capture_run_id>:<frame_id>'. Every view must carry the same number of variants and no view may come from
two runs, so a training run can never mix randomization settings by accident. No interface or Isaac imports
(training reads this module).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


INDEX_NAME = "randomization_index.jsonl"
REPORT_NAME = "report.json"
INDEX_SCHEMA = "g3-raster-randomized-index-v1"
REPORT_SCHEMA = "g3-raster-randomized-report-v1"


def read_variants(run_dirs) -> tuple[dict[str, list[dict]], dict]:
    """({view id: [{'path', 'sha256', 'variant'} in variant order]}, summary) of completed randomized runs.

    The summary records the run directories, their index digests, the randomization digests and seeds, the number
    of views and of variants per view, so a training run's config can say exactly which images it drew from.
    """
    run_dirs = [Path(path) for path in run_dirs]
    if not run_dirs:
        raise ValueError("give at least one randomized Raster run directory")
    views: dict[str, list[dict]] = {}
    owners: dict[str, Path] = {}
    summary = {"dirs": [], "index_sha256": [], "randomization_sha256": set(), "seeds": set()}
    for run in run_dirs:
        report = json.loads((run / REPORT_NAME).read_text(encoding="utf-8"))
        if report.get("schema") != REPORT_SCHEMA or report.get("status") != "complete":
            raise ValueError(f"{run}: not a complete randomized Raster run ({report.get('schema')}, "
                             f"{report.get('status')})")
        index = run / INDEX_NAME
        rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != report["images"]:
            raise ValueError(f"{run}: the index holds {len(rows)} rows, the report {report['images']} images")
        for row in rows:
            if row.get("schema") != INDEX_SCHEMA:
                raise ValueError(f"{index}: row schema {row.get('schema')!r} is not {INDEX_SCHEMA}")
            view = f"{row['capture_run_id']}:{row['frame_id']}"
            if owners.setdefault(view, run) != run:
                raise ValueError(f"view {view} comes from two randomized runs: {owners[view]} and {run}")
            views.setdefault(view, []).append({"path": str(run / row["file"]), "sha256": row["sha256"],
                                               "variant": int(row["variant"])})
        summary["dirs"].append(str(run))
        summary["index_sha256"].append(hashlib.sha256(index.read_bytes()).hexdigest())
        summary["randomization_sha256"].add(report["randomization"]["sha256"])
        summary["seeds"].add(int(report["seed"]))
    counts = set()
    for view, entries in views.items():
        entries.sort(key=lambda entry: entry["variant"])
        if [entry["variant"] for entry in entries] != list(range(1, len(entries) + 1)):
            raise ValueError(f"view {view}: variants {[entry['variant'] for entry in entries]} are not 1..K")
        counts.add(len(entries))
    if len(counts) != 1:
        raise ValueError(f"views carry different numbers of variants: {sorted(counts)}")
    return views, {"dirs": summary["dirs"], "index_sha256": summary["index_sha256"],
                   "randomization_sha256": sorted(summary["randomization_sha256"]), "seeds": sorted(summary["seeds"]),
                   "views": len(views), "variants_per_view": counts.pop(),
                   "images": sum(len(entries) for entries in views.values())}
