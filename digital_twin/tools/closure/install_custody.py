#!/usr/bin/env python3
"""Transfer closure and release custody to the record service, verify the independent copy, and write a custody addendum."""

from __future__ import annotations

import argparse
import csv
import getpass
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


def verify_against_manifest(root: Path, manifest: Path) -> dict:
    """Check every manifest file row against the tree under root."""
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    files = [row for row in rows if row["type"] == "file"]
    bad = []
    started = time.time()
    for index, row in enumerate(files, 1):
        target = root / row["path"]
        if not target.is_file() or digest(target) != row["sha256"]:
            bad.append(row["path"])
        if index % 500 == 0:
            print(f"[CUSTODY verify] root={root} checked={index}/{len(files)} mismatches={len(bad)} elapsed_s={time.time() - started:.0f}", flush=True)
    result = {"root": str(root), "files_checked": len(files), "mismatches": bad[:20], "mismatch_count": len(bad), "elapsed_s": round(time.time() - started, 1)}
    print(f"[CUSTODY verify done] root={root} files={len(files)} mismatches={len(bad)} elapsed_s={result['elapsed_s']}", flush=True)
    return result


def lock_tree(root: Path, gid: int, *, dir_mode: int, file_mode: int) -> int:
    """Set root custody and read-only modes across a tree; returns entries touched."""
    count = 0
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_symlink():
            os.lchown(path, 0, gid)
            continue
        os.chown(path, 0, gid)
        path.chmod(dir_mode if path.is_dir() else file_mode)
        count += 1
    os.chown(root, 0, gid)
    root.chmod(dir_mode)
    return count + 1


def strip_acls(root: Path) -> None:
    """Remove POSIX ACL entries so mode bits are the only permission source."""
    import subprocess

    subprocess.run(["setfacl", "-R", "-b", str(root)], check=True)


def main() -> int:
    """Install custody for the closure, its preservation copy, and the scene release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closure", type=Path, default=Path(knob("DT_M2_CLOSURE", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/closure_001")))
    parser.add_argument("--staging-copy", type=Path, default=Path(knob("DT_M2_STAGING_COPY", f"/data/scratch/{getpass.getuser()}/digital_twin_closure/m2_weeks_01_06_closure_001.staging")))
    parser.add_argument("--preservation", type=Path, default=Path(knob("DT_PRESERVATION_ROOT", "/data/scratch/_preservation/digital_twin/m2_weeks_01_06/closure_001")))
    parser.add_argument("--release", type=Path, default=Path(knob("DT_RELEASE_PACKAGE", "/data/shared/assets/jwst_inspect_scene_v1_1")))
    parser.add_argument("--release-pointer", type=Path, default=Path(knob("DT_RELEASE_POINTER", "/data/shared/assets/jwst_inspect_scene_v1.usd")))
    parser.add_argument("--addendum", type=Path, default=Path(knob("DT_M2_CUSTODY_ADDENDUM", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/closure_001_addenda/custody_001")))
    parser.add_argument("--read-group", default=knob("DT_RECORD_READ_GROUP", "jwst"))
    args = parser.parse_args()
    if os.getuid() != 0:
        raise SystemExit("custody install runs as the record service identity (root)")
    gid = grp.getgrnam(args.read_group).gr_gid
    manifest = args.closure / "manifests/closure_manifest.csv"
    seal = json.loads((args.closure / "seal.json").read_text(encoding="utf-8"))
    if digest(manifest) != seal["manifest_sha256"]:
        raise SystemExit("closure manifest digest does not match seal; refusing custody install")
    print(f"[CUSTODY start] closure={args.closure} manifest_sha256={seal['manifest_sha256'][:12]} entries={seal['entries']}", flush=True)

    live = verify_against_manifest(args.closure, manifest)
    if live["mismatch_count"]:
        raise SystemExit(f"live closure fails fixity: {live['mismatches']}")

    if args.preservation.exists():
        print(f"[CUSTODY preservation] already present {args.preservation}", flush=True)
    else:
        if not args.staging_copy.is_dir():
            raise SystemExit(f"staging copy missing: {args.staging_copy}")
        args.preservation.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(args.staging_copy), str(args.preservation))
        print(f"[CUSTODY preservation] moved {args.staging_copy} -> {args.preservation}", flush=True)
    copy = verify_against_manifest(args.preservation, manifest)
    if copy["mismatch_count"]:
        raise SystemExit(f"preservation copy fails fixity: {copy['mismatches']}")
    for parent in (args.preservation.parent, args.preservation.parent.parent, args.preservation.parent.parent.parent):
        os.chown(parent, 0, gid)
        parent.chmod(0o550)
    touched_copy = lock_tree(args.preservation, gid, dir_mode=0o550, file_mode=0o440)
    touched_live = lock_tree(args.closure, gid, dir_mode=0o550, file_mode=0o440)

    release_group = grp.getgrnam("jwst-digital_twin").gr_gid
    strip_acls(args.release)
    touched_release = lock_tree(args.release, gid, dir_mode=0o550, file_mode=0o440)
    os.chown(args.release_pointer, 0, gid)
    args.release_pointer.chmod(0o440)
    print(f"[CUSTODY release] {args.release} and {args.release_pointer} now root:{args.read_group} read-only entries={touched_release}", flush=True)

    args.addendum.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": "digital-twin-m2-custody-addendum-v1",
        "closure": str(args.closure),
        "closure_manifest_sha256": seal["manifest_sha256"],
        "installed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "custody": {"owner": "root", "group": args.read_group, "dir_mode": "0550", "file_mode": "0440", "entries_locked": touched_live},
        "preservation_copy": {"path": str(args.preservation), "device": os.stat(args.preservation).st_dev, "fixity": copy, "entries_locked": touched_copy},
        "live_fixity": live,
        "scene_release": {"path": str(args.release), "pointer": str(args.release_pointer), "owner": "root", "group": args.read_group, "acls": "removed", "entries_locked": touched_release, "previous_group_gid": release_group},
        "states": {"preservation": "custody_installed_independent_copy_verified", "safe_replay": "pending", "portable_reproduction": "pending"},
        "note": "seal.json is not rewritten; this addendum supersedes the preservation state it recorded",
    }
    out = args.addendum / "custody.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (args.addendum / "custody.json.sha256").write_text(f"{digest(out)}  custody.json\n", encoding="utf-8")
    lock_tree(args.addendum, gid, dir_mode=0o550, file_mode=0o440)
    print(f"[CUSTODY done] addendum={out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
