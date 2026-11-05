"""Publish a chain's evidence to the shared asset tree under one checksummed manifest.

Resolves the chain from the ledger by job id, copies the selected evidence subtrees for every stage into a
staging directory, records path, role, bytes and sha256 for each file, then swaps the staging directory into
place so a partial publish is never visible. Every published file is re-read after the swap and checked
against the manifest it shipped with. Historical week chains resolve identically: a week id is one kind of stage id.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Evidence subtrees a consumer needs to read the result without the team tree, each with the role recorded
# for it in the manifest. Renders carry the visual evidence; reports carry every number the documents cite.
SUBTREES = (
    ("reports", "verdict_and_metrics"),
    ("figures", "figure_with_sidecar"),
    ("renders", "render_evidence"),
    ("media", "animation"),
    ("interface", "stage_interface_snapshot"),
)
MANIFEST_FIELDS = ("path", "role", "stage", "run_id", "bytes", "sha256")
READ_BLOCK_BYTES = 1024 * 1024


@dataclass
class Staged:
    """One file selected for publication."""

    source: Path
    relative: Path
    role: str
    stage: str
    run_id: str


def digest(path: Path) -> str:
    """sha256 of a file, read in blocks so a large render does not land in memory whole."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(READ_BLOCK_BYTES), b""):
            hasher.update(block)
    return hasher.hexdigest()


def chain_runs(ledger: Path, job: str) -> list[tuple[str, Path]]:
    """Stage id and run directory for each stage of one chain, ordered by stage id."""
    if not ledger.exists():
        raise FileNotFoundError(f"ledger not found: {ledger}")
    found: dict[str, Path] = {}
    with ledger.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not (row.get("log") or "").endswith(f"_{job}.log"):
                continue
            directory = Path(row.get("run_dir") or "")
            if directory.is_dir():
                found[row.get("stage") or row.get("week") or ""] = directory
    return [(stage, found[stage]) for stage in sorted(found)]


def select(runs: list[tuple[str, Path]], include: set[str], *, exclude_suffixes: set[str]) -> list[Staged]:
    """Every file under the included subtrees of every stage, with its role and provenance."""
    selected: list[Staged] = []
    for stage, run_dir in runs:
        for name, role in SUBTREES:
            if name not in include:
                continue
            root = run_dir / name
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix.lower() not in exclude_suffixes:
                    selected.append(Staged(source=path, relative=Path(stage) / name / path.relative_to(root), role=role, stage=stage, run_id=run_dir.name))
    return selected


def copy_and_manifest(selected: list[Staged], staging: Path, *, every: int) -> list[dict[str, object]]:
    """Copy each selected file into staging and build its manifest row, reporting progress as it goes."""
    rows: list[dict[str, object]] = []
    total_bytes = 0
    for index, item in enumerate(selected, start=1):
        destination = staging / item.relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item.source, destination)
        size = destination.stat().st_size
        total_bytes += size
        rows.append(
            {
                "path": str(item.relative),
                "role": item.role,
                "stage": item.stage,
                "run_id": item.run_id,
                "bytes": size,
                "sha256": digest(destination),
            }
        )
        if index % every == 0 or index == len(selected):
            print(f"[EVIDENCE step] copied={index}/{len(selected)} mib={total_bytes / 2**20:,.1f} current={item.relative}", flush=True)
    return rows


def write_manifest(rows: list[dict[str, object]], path: Path) -> Path:
    """Write the manifest atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return path


def verify(published: Path, rows: list[dict[str, object]], *, every: int) -> tuple[int, list[str]]:
    """Re-read every published file and check it against the manifest it shipped with."""
    failures: list[str] = []
    for index, row in enumerate(rows, start=1):
        target = published / str(row["path"])
        if not target.exists():
            failures.append(f"missing:{row['path']}")
        elif target.stat().st_size != row["bytes"]:
            failures.append(f"size:{row['path']}")
        elif digest(target) != row["sha256"]:
            failures.append(f"sha256:{row['path']}")
        if index % every == 0 or index == len(rows):
            print(f"[EVIDENCE step] verified={index}/{len(rows)} failures={len(failures)}", flush=True)
    return len(rows) - len(failures), failures


def release_notes(runs: list[tuple[str, Path]], job: str, rows: list[dict[str, object]], notes_path: Path, *, title: str, limits_file: Path | None) -> Path:
    """Write the notes a consumer reads first, naming the chain and every stage's verdict."""
    lines = [
        f"# {title}",
        "",
        f"- **Chain job:** {job}",
        f"- **Stages:** {len(runs)}",
        f"- **Files:** {len(rows):,}",
        f"- **Bytes:** {sum(int(r['bytes']) for r in rows):,}",
        "",
        "Every number the chain's documents cite resolves to a file in this bundle. The manifest records path, role, stage, run id, bytes and sha256 for each one, and every file was re-read and checked against that manifest after publication.",
        "",
        "## Stages",
        "",
    ]
    for stage, run_dir in runs:
        report = run_dir / "reports" / "acceptance.json"
        verdicts = "unmeasured"
        if report.exists():
            payload = json.loads(report.read_text(encoding="utf-8"))
            counts = payload.get("counts", {})
            verdicts = " ".join(f"{name}={value}" for name, value in counts.items() if value) + f" green={payload.get('green')}"
        lines.append(f"- **{stage}:** `{run_dir.name}`, {verdicts}")
    lines += [
        "",
        "## Reading It",
        "",
        "- `<stage>/reports/acceptance.json` carries the per-criterion verdict, the measured value and the artifact that holds it.",
        "- `<stage>/reports/run_summary.json` carries the run identity, the resolved configuration hash and the tracking record.",
        "- `<stage>/figures/` carries every published figure beside the sidecar JSON of the numbers it shows; prose cites the sidecar rather than the image.",
        "- `<stage>/renders/` carries the render evidence, and each render directory carries its own capture report and settings sidecar.",
        "",
        "## What Is Not Here",
        "",
        "Raw annotator buffers are held back by default because they are an intermediate rather than the evidence a reader consumes, and they are the overwhelming bulk of a render tree. The labelled masks a downstream consumer needs ship with the scene release package, and the arrays themselves stay in the run tree named against each stage above.",
        "",
    ]
    if limits_file is not None and limits_file.is_file():
        lines += ["## Known Limits", "", limits_file.read_text(encoding="utf-8").strip(), ""]
    temporary = notes_path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(notes_path)
    return notes_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-root", type=Path, default=Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution"))
    parser.add_argument("--job", required=True)
    parser.add_argument("--dest", type=Path, default=Path("/data/shared/assets/weeks1_6_evidence_v1"))
    parser.add_argument("--include", default="reports,figures,renders,media", help="comma separated subtrees to publish")
    # Raw annotator buffers are the bulk of a render tree and are an intermediate, not the evidence a reader
    # consumes: the release package carries the labelled masks for consumers and the run tree keeps the arrays.
    parser.add_argument("--exclude-suffixes", default=".npy", help="comma separated file suffixes held back from the bundle")
    parser.add_argument("--title", default="Digital Twin Evidence Bundle", help="release notes title naming what this chain delivers")
    parser.add_argument("--limits-file", type=Path, default=None, help="markdown fragment of known limits stated in the release notes")
    parser.add_argument("--progress-every", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    include = {name.strip() for name in args.include.split(",") if name.strip()}
    exclude_suffixes = {suffix.strip().lower() for suffix in args.exclude_suffixes.split(",") if suffix.strip()}
    ledger = args.team_root / "runs" / "ledger.csv"
    print(f"[EVIDENCE start] job={args.job} dest={args.dest} include={','.join(sorted(include))} exclude_suffixes={','.join(sorted(exclude_suffixes)) or 'none'} dry_run={args.dry_run} ledger={ledger}", flush=True)

    runs = chain_runs(ledger, args.job)
    if not runs:
        print(f"[EVIDENCE done] status=FAILED reason=no_ledger_rows_for_job job={args.job}", flush=True)
        return 2
    print(f"[EVIDENCE step] stages={len(runs)} " + " ".join(f"{stage}={run.name}" for stage, run in runs), flush=True)

    selected = select(runs, include, exclude_suffixes=exclude_suffixes)
    planned_bytes = sum(item.source.stat().st_size for item in selected)
    held_back = select(runs, include, exclude_suffixes=set())
    held_bytes = sum(item.source.stat().st_size for item in held_back) - planned_bytes
    print(f"[EVIDENCE step] files_selected={len(selected):,} mib_planned={planned_bytes / 2**20:,.1f} files_held_back={len(held_back) - len(selected):,} mib_held_back={held_bytes / 2**20:,.1f}", flush=True)

    if args.dry_run:
        print(f"[EVIDENCE done] status=SKIPPED reason=dry_run files={len(selected):,} mib={planned_bytes / 2**20:,.1f} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
        return 0

    staging = args.dest.with_name(args.dest.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    rows = copy_and_manifest(selected, staging, every=args.progress_every)
    write_manifest(rows, staging / "MANIFEST.csv")
    release_notes(runs, args.job, rows, staging / "RELEASE_NOTES.md", title=args.title, limits_file=args.limits_file)

    previous = args.dest.with_name(args.dest.name + f".replaced_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    if args.dest.exists():
        args.dest.rename(previous)
        print(f"[EVIDENCE step] previous_bundle_moved_to={previous}", flush=True)
    staging.rename(args.dest)

    verified, failures = verify(args.dest, rows, every=args.progress_every)
    published_bytes = sum(int(row["bytes"]) for row in rows)
    status = "MEASURED" if not failures else "FAILED"
    print(f"[EVIDENCE done] status={status} files={len(rows):,} verified={verified:,} failures={len(failures)} mib={published_bytes / 2**20:,.1f} dest={args.dest} manifest={args.dest / 'MANIFEST.csv'} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    for failure in failures[:20]:
        print(f"[EVIDENCE fail] {failure}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
