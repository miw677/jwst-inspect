#!/usr/bin/env python3
"""Build the review bundles for one run, from the manifest packaging already verified.

The full bundle a run publishes is the evidence: every raw annotator array, every OpenEXR frame, the profiler
trace and its database, the executed notebook and its embedded-image HTML. It is also several hundred megabytes,
and a reviewer who wants to read the findings and look at the figures should not have to move that to do it. Two
previous review rounds were served by hand-typed rsync exclude lists, which is exactly the kind of step that is
reproducible until the person who typed it is unavailable, so both lists live here.

The slim bundle drops four categories and nothing else:

  * `.npy` and `.exr` buffers, which are the inputs every published figure was computed from. The figure, its
    sidecar and the numbers derived from it all stay; what goes is the pixel data behind them.
  * The Nsight report and its SQLite export, which need Nsight to open and are a profiling artifact rather than
    a finding.
  * `outputs/capture/sweep_blocks/`, the per-block render intermediates. The sweep's results, tables and figures
    are elsewhere in the tree.
  * The executed notebook and its HTML export, which are the same document as the two PDFs beside the bundle.

Everything dropped is in the full bundle, and the sidecar written here says so by name and by digest, so the
slim bundle is a smaller view of a verified thing rather than a differently-scoped one. Both bundles are built
at gzip level 6: on this tree level 9 spent about half a minute to save under two percent.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
import shutil
import tarfile
import datetime as dt
from pathlib import Path

COMPRESS_LEVEL = 6

# Never bundled, in either form: caches and editor droppings are not evidence and are not reproducible.
ALWAYS_EXCLUDE = (
    "**/__pycache__/**",
    "**/*.pyc",
    "**/.ipynb_checkpoints/**",
    "checkpoints/**",
)

# The slim view's exclusions, each paired with what a reader loses and where to get it back.
SLIM_EXCLUDE = {
    "**/*.npy": "raw annotator buffers; every figure and statistic computed from them is kept",
    "**/*.exr": "linear OpenEXR frames; the tone-mapped PNG and the measured radiance statistics are kept",
    "**/*.nsys-rep": "Nsight Systems report; the parsed summaries in outputs/reports are kept",
    "**/*.sqlite": "Nsight SQLite export; the parsed summaries in outputs/reports are kept",
    "outputs/capture/sweep_blocks/**": "per-block sample-count render intermediates; the sweep tables and figures are kept",
    "outputs/exports/*.ipynb": "executed notebook; the same document ships as a PDF beside this bundle",
    "outputs/exports/*.html": "embedded-image HTML export; the same document ships as a PDF beside this bundle",
}


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_paths(run_root: Path) -> list[str]:
    """The run's own verified file list, or a walk of the tree when packaging has not written one yet."""
    manifest = run_root / "outputs/final_manifest.csv"
    if manifest.is_file():
        with open(manifest, newline="") as handle:
            return [row["path"] for row in csv.DictReader(handle)]
    return sorted(str(p.relative_to(run_root)) for p in run_root.rglob("*") if p.is_file())


def matches(rel: str, patterns) -> str | None:
    for pattern in patterns:
        if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, pattern.lstrip("*/")):
            return pattern
    return None


def build(run_root: Path, out_path: Path, paths: list[str], excludes: dict[str, str]) -> dict:
    kept, dropped = [], {}
    for rel in paths:
        if matches(rel, ALWAYS_EXCLUDE):
            continue
        pattern = matches(rel, excludes)
        if pattern:
            dropped.setdefault(pattern, []).append(rel)
        elif (run_root / rel).is_file():
            kept.append(rel)
    with tarfile.open(out_path, "w:gz", compresslevel=COMPRESS_LEVEL) as tar:
        for rel in kept:
            tar.add(run_root / rel, arcname=f"{run_root.name}/{rel}")
    digest = sha256_file(out_path)
    (out_path.parent / f"{out_path.name}.sha256").write_text(f"{digest}  {out_path.name}\n")
    return {
        "bundle": out_path.name,
        "sha256": digest,
        "bytes": out_path.stat().st_size,
        "files": len(kept),
        "excluded": {pattern: {"files": len(rels), "reason": excludes[pattern], "examples": rels[:3]}
                     for pattern, rels in sorted(dropped.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--p1-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--full", action="store_true",
                        help="also build the whole-tree review bundle. Packaging does not: the verified release bundle it "
                             "writes already carries the same files, and a second copy of it is a second thing to keep in step")
    parser.add_argument("--pdfs", action="store_true", default=True,
                        help="copy the run's review and notebook PDFs beside the bundles, which is what a reviewer opens first")
    args = parser.parse_args()

    run_root = args.p1_root / "runs" / args.run_id
    assert run_root.is_dir(), f"no run tree at {run_root}"
    bundles = args.p1_root / "bundles"
    bundles.mkdir(exist_ok=True)
    paths = manifest_paths(run_root)

    record = {
        "run_id": args.run_id,
        "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "built_by": f"assets/{Path(__file__).name}",
        "builder_sha256": sha256_file(Path(__file__)),
        "source_file_list": "outputs/final_manifest.csv" if (run_root / "outputs/final_manifest.csv").is_file() else "tree walk",
        "compresslevel": COMPRESS_LEVEL,
        "release_bundle": f"phase1_{args.run_id}.tar.gz",
        "note": "every file the slim bundle drops is present in the release bundle named above, whose digest is in the release index",
    }
    record["slim"] = build(run_root, bundles / f"phase1_{args.run_id}_review_slim.tar.gz", paths, SLIM_EXCLUDE)
    if args.full:
        record["full"] = build(run_root, bundles / f"phase1_{args.run_id}_review.tar.gz", paths, {})

    if args.pdfs:
        copied = []
        for source, target in (("phase1_review_report.pdf", f"phase1_{args.run_id}_review_report.pdf"),
                               ("phase1_weeks1_2_notebook.pdf", f"phase1_{args.run_id}_notebook.pdf")):
            src = run_root / "outputs/exports" / source
            if src.is_file():
                shutil.copy2(src, bundles / target)
                copied.append({"pdf": target, "bytes": src.stat().st_size, "sha256": sha256_file(src)})
        record["pdfs"] = copied

    sidecar = bundles / f"phase1_{args.run_id}_review_bundles.json"
    sidecar.write_text(json.dumps(record, indent=2) + "\n")
    slim = record["slim"]
    print(f"review slim bundle {slim['bundle']}: {slim['files']} files, {slim['bytes'] / 1024**2:.1f} MB at gzip {COMPRESS_LEVEL}, "
          f"{sum(v['files'] for v in slim['excluded'].values())} file(s) dropped across {len(slim['excluded'])} pattern(s), sha256 {slim['sha256'][:16]}")
    if args.full:
        print(f"review full bundle {record['full']['bundle']}: {record['full']['files']} files, {record['full']['bytes'] / 1024**2:.1f} MB")
    print(f"sidecar {sidecar.name} names every exclusion and points at {record['release_bundle']} for the dropped bytes")


if __name__ == "__main__":
    main()
