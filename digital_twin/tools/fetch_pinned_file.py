#!/usr/bin/env python3
"""Download one third-party file from its recorded source URL, refuse it unless its sha256 matches the pin, and write it with a provenance record beside it.

This is how a pinned third-party file in the shared asset tree (for example the ResNet-50 weights the regression suite embeds with) is reproduced from a clean clone: the published bytes are only accepted if a fresh download reproduces them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path


def knobs() -> dict[str, int]:
    """Transfer chunk and stall window; each is an environment knob with a documented default."""
    return {
        "chunk_bytes": int(os.environ.get("DT_FETCH_CHUNK_BYTES", str(8 * 2**20))),
        "stall_s": int(os.environ.get("DT_FETCH_STALL_S", "120")),
    }


def fetch(url: str, sha256: str, out_dir: Path) -> dict[str, object]:
    """Stream the URL to a temporary file, verify its digest, then move it into place and return its provenance."""
    settings = knobs()
    name = Path(urllib.request.urlparse(url).path).name
    target, partial = out_dir / name, out_dir / f"{name}.partial"
    retrieved = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    print(f"fetching {url} retrieved_at_utc={retrieved} expect_sha256={sha256[:16]} into {out_dir}", flush=True)
    digest, size, next_report = hashlib.sha256(), 0, settings["chunk_bytes"] * 8
    with urllib.request.urlopen(url, timeout=settings["stall_s"]) as response, partial.open("wb") as handle:
        while chunk := response.read(settings["chunk_bytes"]):
            handle.write(chunk)
            digest.update(chunk)
            size += len(chunk)
            if size >= next_report:
                print(f"  received {size / 2**20:.1f} MiB", flush=True)
                next_report += settings["chunk_bytes"] * 8
    actual = digest.hexdigest()
    if actual != sha256:
        partial.unlink()
        raise SystemExit(f"refused: {url} gave sha256 {actual}, pinned {sha256}; nothing written")
    partial.replace(target)
    record = {"schema": "dt-pinned-file-v1", "file": name, "bytes": size, "sha256": actual, "source_url": url, "retrieved_at_utc": retrieved, "slurm_job_id": os.environ.get("SLURM_JOB_ID", "absent")}
    (out_dir / f"{name}.provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"verified {name} bytes={size} sha256={actual[:16]} -> {target}")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True, help="empty directory to write into")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise SystemExit(f"refused: {args.out} is not empty")
    fetch(args.url, args.sha256, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
