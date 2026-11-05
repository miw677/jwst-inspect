#!/usr/bin/env python3
"""Administrator install of a fetch intake into /data/shared/raw: re-hash every staged file against intake.json, copy each read-only to its raw_relpath, append its row to the raw manifest, and place the intake records under provenance. Dry run unless --apply; run --apply as root between `jwst-raw-lock unlock` and `jwst-raw-lock lock --baseline`."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

RAW_ROOT = Path(os.environ.get("DT_RAW_ROOT", "/data/shared/raw"))
MANIFEST_FIELDS = ["dataset", "relpath", "bytes", "sha256", "source_url", "retrieved_at_utc"]
FILE_MODE = 0o444
DIR_MODE = 0o555


def sha256_file(path: Path) -> str:
    """Digest of the bytes on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intake", type=Path, help="intake root holding intake.json, raw_manifest_rows.csv and *_record.json")
    parser.add_argument("--apply", action="store_true", help="install; without it the tool only verifies and prints the plan")
    args = parser.parse_args()
    doc = json.loads((args.intake / "intake.json").read_text(encoding="utf-8"))
    manifest = RAW_ROOT / "manifest.csv"
    existing = {row["relpath"]: row for row in csv.DictReader(manifest.open(encoding="utf-8"))}
    print(f"[RAW INSTALL] intake={args.intake} files={len(doc['files'])} raw_root={RAW_ROOT} apply={args.apply} manifest_rows={len(existing)}", flush=True)
    plan = []
    for row in doc["files"]:
        source = args.intake / row["file"]
        digest = sha256_file(source)
        if digest != row["sha256"] or source.stat().st_size != row["bytes"]:
            raise SystemExit(f"staged file changed since fetch: {source} sha256={digest} expected {row['sha256']}")
        dest = RAW_ROOT / row["raw_relpath"]
        prior = existing.get(row["raw_relpath"])
        if prior and prior["sha256"] != row["sha256"]:
            raise SystemExit(f"{row['raw_relpath']} is already in the raw manifest with sha256 {prior['sha256']}; a different file needs a new relpath")
        if dest.exists() and sha256_file(dest) != row["sha256"]:
            raise SystemExit(f"{dest} exists with different bytes; refusing to overwrite raw data")
        plan.append((source, dest, row, prior is None))
        print(f"[RAW INSTALL plan] {row['raw_relpath']} bytes={row['bytes']:,} sha256={row['sha256'][:16]} new_manifest_row={prior is None} exists={dest.exists()}", flush=True)
    records = sorted(args.intake.glob("*_record.json"))
    record_rows = []
    for record in records:
        target = RAW_ROOT / "provenance" / record.name
        if target.exists() and sha256_file(target) != sha256_file(record):
            raise SystemExit(f"{target} exists with different bytes")
        # the raw lock's coverage gate needs every provenance record in the manifest too, citing its largest source
        body = json.loads(record.read_text(encoding="utf-8"))
        largest = max(body["file_details"].values(), key=lambda d: d["bytes"])
        relpath = f"provenance/{record.name}"
        if relpath not in existing:
            record_rows.append({"dataset": body["dataset"], "relpath": relpath, "bytes": record.stat().st_size, "sha256": sha256_file(record), "source_url": f"local-acquisition-record-of:{largest['source_url']}", "retrieved_at_utc": min(d["retrieved_at_utc"] for d in body["file_details"].values())})
        print(f"[RAW INSTALL plan] {relpath} new_manifest_row={relpath not in existing}", flush=True)
    if not args.apply:
        print(f"[RAW INSTALL] verified {len(plan)} files and {len(records)} records; rerun with --apply as root to install", flush=True)
        return 0
    if os.geteuid() != 0:
        raise SystemExit("--apply must run as root (sudo), between jwst-raw-lock unlock and lock --baseline")
    for source, dest, row, _new in plan:
        for parent in reversed([p for p in dest.parents if str(p).startswith(str(RAW_ROOT)) and p != RAW_ROOT]):
            if not parent.exists():
                parent.mkdir(mode=DIR_MODE)
                shutil.chown(parent, "root", "jwst")
        if not dest.exists():
            tmp = dest.with_name(dest.name + ".installing")
            shutil.copyfile(source, tmp)
            os.chmod(tmp, FILE_MODE)
            shutil.chown(tmp, "root", "jwst")
            tmp.replace(dest)
        if sha256_file(dest) != row["sha256"]:
            raise SystemExit(f"installed copy differs: {dest}")
    new_rows = [row for _s, _d, row, new in plan if new]
    with manifest.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        for row in new_rows:
            writer.writerow({"dataset": row["dataset"], "relpath": row["raw_relpath"], "bytes": row["bytes"], "sha256": row["sha256"], "source_url": row["source_url"], "retrieved_at_utc": row["retrieved_at_utc"]})
        for row in record_rows:
            writer.writerow(row)
    for record in records:
        target = RAW_ROOT / "provenance" / record.name
        if not target.exists():
            shutil.copyfile(record, target)
            os.chmod(target, FILE_MODE)
            shutil.chown(target, "root", "jwst")
    print(f"[RAW INSTALL] installed {len(plan)} files, appended {len(new_rows)} file rows and {len(record_rows)} record rows to the manifest, placed {len(records)} provenance records; now run jwst-raw-lock lock --baseline", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
