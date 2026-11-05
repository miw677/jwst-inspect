#!/usr/bin/env python3
"""Stage the sponsor brief for the shared converter: the committed markdown and every figure it cites, copied from bound roots into one directory with a manifest of bytes and sha256.

The markdown cites figures as `assets/<id>.<ext>`, the shared converter's resource convention; the figure list names each figure's source under a root the command line binds, so the
committed files never carry a private path. A figure the markdown cites but the list lacks, or a listed source that is absent, refuses the stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--brief", type=Path, default=PACKAGE / "docs/reports/sponsor_brief/sponsor_brief_v1.md")
    parser.add_argument("--figures", type=Path, default=PACKAGE / "config/brief/brief_figures_v1.json")
    parser.add_argument("--root", action="append", default=[], help="name=path binding for the {name} roots the figure sources use")
    parser.add_argument("--out", type=Path, required=True, help="empty staging directory inside the allocated attempt")
    args = parser.parse_args()
    roots = dict(item.split("=", 1) for item in args.root)
    spec = json.loads(args.figures.read_text())
    text = args.brief.read_text()
    cited = sorted(set(re.findall(r"\(assets/([A-Za-z0-9_.-]+)\)", text)))
    listed = {f"{item['id']}{Path(item['source']).suffix}": item for item in spec["figures"]}
    missing = [name for name in cited if name not in listed]
    if missing:
        raise SystemExit(f"the brief cites figures the list does not name: {missing}")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; a staged brief is never overwritten")
    (args.out / "assets").mkdir(parents=True, exist_ok=True)
    print(f"[BRIEF] stage brief={args.brief} figures={len(cited)} of {len(listed)} listed roots={roots} out={args.out}", flush=True)
    rows = []
    for name in cited:
        item = listed[name]
        source = Path(item["source"].format(**roots))
        if not source.is_file():
            raise SystemExit(f"figure {item['id']}: source {source} is absent")
        target = args.out / "assets" / name
        shutil.copy2(source, target)
        rows.append({"id": item["id"], "file": f"assets/{name}", "source": str(source), "evidence": item.get("evidence"), "bytes": target.stat().st_size, "sha256": sha256(target)})
        print(f"[BRIEF figure] {item['id']} bytes={rows[-1]['bytes']} sha256={rows[-1]['sha256'][:12]} source={source}", flush=True)
    shutil.copy2(args.brief, args.out / args.brief.name)
    manifest = {"schema": "brief-stage-v1", "staged_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"),
                "brief": {"file": args.brief.name, "sha256": sha256(args.out / args.brief.name)}, "figures_list": {"path": str(args.figures), "sha256": sha256(args.figures)}, "figures": rows}
    (args.out / "stage_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[BRIEF] staged {len(rows)} figures manifest={args.out / 'stage_manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
