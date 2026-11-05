#!/usr/bin/env python3
"""Seal a safe-replay addendum for the M2 closure from a completed private replay root."""

from __future__ import annotations

import argparse
import csv
import grp
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def digest(path: Path) -> str:
    """SHA-256 of one file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 23), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> int:
    """Copy replay evidence beside the closure and seal it read-only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--closure", type=Path, default=Path(knob("DT_M2_CLOSURE", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/closure_001")))
    parser.add_argument("--addendum", type=Path, default=Path(knob("DT_M2_REPLAY_ADDENDUM", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/closure_001_addenda/safe_replay_001")))
    parser.add_argument("--read-group", default=knob("DT_RECORD_READ_GROUP", "jwst"))
    parser.add_argument("--public-release", type=Path, default=Path(knob("DT_RELEASE_PACKAGE", "/data/shared/assets/jwst_inspect_scene_v1_1")))
    args = parser.parse_args()
    if os.getuid() != 0:
        raise SystemExit("addendum sealing runs as the record service identity")
    root = args.replay_root.resolve()
    status = json.loads((root / "replay_status.json").read_text(encoding="utf-8"))
    if not (status["status"] == "completed" and status["protected_unchanged"] and status["computation_complete_marker"]):
        raise SystemExit(f"replay not acceptable: {status}")
    if args.addendum.exists():
        raise SystemExit(f"addendum exists: {args.addendum}")
    seal = json.loads((args.closure / "seal.json").read_text(encoding="utf-8"))
    replay_meta = json.loads((root / "replay.json").read_text(encoding="utf-8"))
    if replay_meta["closure_manifest_sha256"] != seal["manifest_sha256"]:
        raise SystemExit("replay was prepared from a different closure manifest")
    matrix = list(csv.DictReader((root / "evidence/acceptance_matrix.csv").open(encoding="utf-8")))
    verdict_col = next(c for c in matrix[0] if c in ("verdict", "status", "result"))
    verdicts = {}
    for row in matrix:
        verdicts[row[verdict_col]] = verdicts.get(row[verdict_col], 0) + 1
    weeks = []
    for run in sorted((root / "runs").glob("*_week_0*_full")):
        acc = json.load((run / "reports/acceptance.json").open(encoding="utf-8"))
        weeks.append({"run_id": run.name, "green": acc["green"], "counts": acc["counts"]})
    private_release = root / "assets/jwst_inspect_scene_v1_1"
    release_acc = json.load((private_release / "acceptance_report.json").open(encoding="utf-8"))
    rows = list(csv.DictReader((args.public_release / "asset_manifest.csv").open(encoding="utf-8")))
    path_col = next(c for c in rows[0] if "path" in c.lower())
    sha_col = next(c for c in rows[0] if "sha" in c.lower())
    identical = sum(1 for r in rows if (private_release / r[path_col]).is_file() and digest(private_release / r[path_col]) == r[sha_col])
    args.addendum.mkdir(parents=True)
    copied = []
    for rel in ("replay_status.json", "replay.json", "replay.env", "protected_before.csv", "protected_after.csv", "evidence/acceptance_matrix.csv"):
        src = root / rel
        dst = args.addendum / rel.replace("/", "__")
        shutil.copy2(src, dst)
        copied.append({"path": dst.name, "sha256": digest(dst), "bytes": dst.stat().st_size})
    for run in sorted((root / "runs").glob("*_week_0*_full")):
        dst = args.addendum / f"{run.name}__acceptance.json"
        shutil.copy2(run / "reports/acceptance.json", dst)
        copied.append({"path": dst.name, "sha256": digest(dst), "bytes": dst.stat().st_size})
    dst = args.addendum / "private_release__acceptance_report.json"
    shutil.copy2(private_release / "acceptance_report.json", dst)
    copied.append({"path": dst.name, "sha256": digest(dst), "bytes": dst.stat().st_size})
    record = {
        "schema": "digital-twin-m2-safe-replay-addendum-v1",
        "closure": str(args.closure),
        "closure_manifest_sha256": seal["manifest_sha256"],
        "replay_root": str(root),
        "slurm_job_id": status["slurm_job_id"],
        "protected_unchanged": status["protected_unchanged"],
        "acceptance_matrix": verdicts,
        "weeks": weeks,
        "private_release": {"path": str(private_release), "green": release_acc["green"], "dimensions_passing": release_acc["dimensions_passing"], "dimensions_total": release_acc["dimensions_total"]},
        "byte_identity_against_public_release": {"manifest_rows": len(rows), "identical": identical, "different": len(rows) - identical, "note": "run identifiers and path-traced renders differ; byte identity is the portable_reproduction question, which stays pending"},
        "operating_point": {"shards": 32, "cpus": 32, "memory_gib": 256, "release_workers": 8, "filmstrip_workers": 8, "partition": "interactive"},
        "states": {"safe_replay": "proven_private_replay_unchanged_protected_hashes", "portable_reproduction": "pending"},
        "files": copied,
        "sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "seal.json is not rewritten; this addendum supersedes the safe_replay state it recorded",
    }
    out = args.addendum / "safe_replay.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (args.addendum / "safe_replay.json.sha256").write_text(f"{digest(out)}  safe_replay.json\n", encoding="utf-8")
    gid = grp.getgrnam(args.read_group).gr_gid
    for path in sorted(args.addendum.rglob("*"), reverse=True):
        os.chown(path, 0, gid)
        path.chmod(0o550 if path.is_dir() else 0o440)
    os.chown(args.addendum, 0, gid)
    args.addendum.chmod(0o550)
    print(f"[ADDENDUM sealed] {out} job={status['slurm_job_id']} matrix={verdicts} weeks_green={sum(w['green'] for w in weeks)}/{len(weeks)} identical_bytes={identical}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
