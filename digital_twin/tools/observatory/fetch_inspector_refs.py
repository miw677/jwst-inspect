#!/usr/bin/env python3
"""Download the inspector v3 component datasheets named in config/observatory/inspector_refs_v3.csv into a staging folder and write their manifest.

Every download prints its source URL and retrieved-at time first; a file already staged with its recorded digest is a
cache hit that prints its age. The manifest records URL, file, bytes, sha256, HTTP status, content type and retrieved-at,
which is what the administrator lands under /data/shared/raw/inspector_refs and what the trade study pins.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
USER_AGENT = os.environ.get("OBS_REFS_USER_AGENT", "Mozilla/5.0 (X11; Linux x86_64) jwst-inspect-datasheet-fetch")
READ_TIMEOUT_S = float(os.environ.get("OBS_REFS_READ_TIMEOUT_S", "120"))
RETRIES = int(os.environ.get("OBS_REFS_RETRIES", "2"))
BACKOFF_S = float(os.environ.get("OBS_REFS_BACKOFF_S", "5"))
FIELDS = ("name", "url", "file", "kind", "component", "bytes", "sha256", "http_status", "content_type", "retrieved_at_utc")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, destination: Path) -> tuple[int, str]:
    """Download one URL atomically, with bounded visible retries on transport failure."""
    for attempt in range(RETRIES + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=READ_TIMEOUT_S) as response:
                temporary = destination.with_suffix(destination.suffix + ".part")
                temporary.write_bytes(response.read())
                temporary.replace(destination)
                return int(response.status), response.headers.get("Content-Type", "")
        except OSError as exc:
            if attempt == RETRIES:
                raise
            print(f"[REFS retry] url={url} attempt={attempt + 1}/{RETRIES} error={exc} backoff_s={BACKOFF_S}", flush=True)
            time.sleep(BACKOFF_S * (attempt + 1))
    raise RuntimeError("unreachable")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs", type=Path, default=PACKAGE / "config/observatory/inspector_refs_v3.csv")
    parser.add_argument("--out", type=Path, default=Path(f"/data/scratch/{os.environ.get('USER', 'unknown')}/inspector_v3/inspector_refs_staging"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.csv"
    previous = {row["name"]: row for row in csv.DictReader(manifest_path.open())} if manifest_path.is_file() else {}
    rows = []
    refs = list(csv.DictReader(args.refs.open()))
    print(f"[REFS start] refs={len(refs)} list={args.refs} out={args.out}", flush=True)
    for index, ref in enumerate(refs, 1):
        target = args.out / ref["file"]
        known = previous.get(ref["name"])
        if known and target.is_file() and known["url"] == ref["url"] and sha256(target) == known["sha256"]:
            age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(known["retrieved_at_utc"])).total_seconds() / 3600
            print(f"[REFS hit] {index}/{len(refs)} name={ref['name']} path={target} retrieved_at={known['retrieved_at_utc']} age_h={age_h:.1f}", flush=True)
            rows.append(known)
            continue
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        print(f"[REFS miss] {index}/{len(refs)} name={ref['name']} url={ref['url']} retrieved_at={stamp}", flush=True)
        status, content_type = fetch(ref["url"], target)
        row = {"name": ref["name"], "url": ref["url"], "file": ref["file"], "kind": ref["kind"], "component": ref["component"], "bytes": target.stat().st_size, "sha256": sha256(target), "http_status": status, "content_type": content_type, "retrieved_at_utc": stamp}
        print(f"[REFS stored] name={row['name']} bytes={row['bytes']} sha256={row['sha256'][:16]} status={status} type={content_type}", flush=True)
        rows.append(row)
    temporary = manifest_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({k: row.get(k, "") for k in FIELDS} for row in rows)
    temporary.replace(manifest_path)
    print(f"[REFS done] refs={len(rows)} manifest={manifest_path} sha256={sha256(manifest_path)[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
