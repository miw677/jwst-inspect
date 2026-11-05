#!/usr/bin/env python3
"""Write or check a freeze manifest: exact digests of the M2 source paths or of the dated weekly status reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


# Frozen paths are the exact-byte M2 compatibility record; they change only through an administrator-reviewed request and a decision entry.
FROZEN_GLOBS = (
    "archive/m2_weeks_01_06/notebooks/week_0[1-6].py",
    "archive/m2_weeks_01_06/config/week_0[1-6].yaml",
    "archive/m2_weeks_01_06/plans/*",
    "archive/m2_weeks_01_06/run_week.sbatch",
    "archive/m2_weeks_01_06/run_weeks.sbatch",
    "archive/m2_weeks_01_06/run_weeks_optimized.sbatch",
    "archive/m2_weeks_01_06/run_shared_remediation.sbatch",
)
# A dated weekly status report and its PDF are frozen the day they are generated; a superseded report gets a new date, never an edit.
WEEKLY_STATUS_GLOBS = (
    "docs/reports/weekly_status/[0-9]*_group1_weekly_status.md",
    "docs/reports/weekly_status/[0-9]*_group1_weekly_status.pdf",
)
# set name -> (globs, default manifest path, append-only)
FREEZE_SETS = {
    "m2": (FROZEN_GLOBS, "research/freeze_m2.csv", False),
    "weekly_status": (WEEKLY_STATUS_GLOBS, "docs/reports/weekly_status/freeze.csv", True),
}


def digest(path: Path) -> str:
    """SHA-256 of one file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            hasher.update(block)
    return hasher.hexdigest()


def frozen_files(root: Path, globs: tuple[str, ...] = FROZEN_GLOBS) -> list[Path]:
    """Resolve the frozen globs under a package root."""
    files: set[Path] = set()
    for pattern in globs:
        files.update(path for path in root.glob(pattern) if path.is_file())
    return sorted(files)


def compute(root: Path, globs: tuple[str, ...] = FROZEN_GLOBS) -> list[dict]:
    """Digest rows for the frozen set."""
    return [{"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)} for path in frozen_files(root, globs)]


def read_manifest(manifest: Path) -> dict[str, dict]:
    """Rows keyed by path, or empty when the manifest does not exist yet."""
    if not manifest.is_file():
        return {}
    return {row["path"]: row for row in csv.DictReader(manifest.open(encoding="utf-8"))}


def write(root: Path, out: Path, globs: tuple[str, ...] = FROZEN_GLOBS, append_only: bool = False) -> int:
    """Write the manifest atomically; an append-only set refuses to re-digest a file it already froze."""
    rows = compute(root, globs)
    if append_only:
        frozen = read_manifest(out)
        edited = sorted(row["path"] for row in rows if row["path"] in frozen and frozen[row["path"]]["sha256"] != row["sha256"])
        if edited:
            print(f"[FREEZE write] refused: frozen files edited={edited}; publish a new dated report instead", flush=True)
            return 1
        rows = sorted({**frozen, **{row["path"]: row for row in rows}}.values(), key=lambda row: row["path"])
    temporary = out.with_suffix(out.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out)
    print(f"[FREEZE write] root={root} files={len(rows)} manifest={out} append_only={append_only}", flush=True)
    return 0


def check(root: Path, manifest: Path, globs: tuple[str, ...] = FROZEN_GLOBS) -> int:
    """Fail on any drift between the manifest and the tree."""
    expected = read_manifest(manifest)
    actual = {row["path"]: row for row in compute(root, globs)}
    drift = sorted(set(expected) ^ set(actual)) + sorted(path for path in expected if path in actual and expected[path]["sha256"] != actual[path]["sha256"])
    if drift:
        print(f"[FREEZE check] root={root} drift_count={len(drift)} first={drift[:5]}", flush=True)
        return 1
    print(f"[FREEZE check] root={root} files={len(actual)} drift=0", flush=True)
    return 0


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write", "check"))
    parser.add_argument("--root", type=Path, default=Path(knob("DT_PACKAGE_ROOT", str(Path(__file__).resolve().parents[1]))))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--set", dest="freeze_set", choices=sorted(FREEZE_SETS), default="m2")
    args = parser.parse_args()
    globs, default_manifest, append_only = FREEZE_SETS[args.freeze_set]
    manifest = args.manifest or args.root / default_manifest
    if args.command == "write":
        return write(args.root, manifest, globs, append_only)
    return check(args.root, manifest, globs)


if __name__ == "__main__":
    sys.exit(main())
