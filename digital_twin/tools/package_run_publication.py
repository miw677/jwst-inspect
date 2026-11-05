"""Package chosen folders of a sealed run of record as a shared-asset publication source, verbatim, with REPRODUCE.json, provenance.json and a README naming the run, its commit and its pinned inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="the run directory inside the sealed record")
    parser.add_argument("--include", nargs="+", required=True, help="folders or files of the run to publish, relative to --run")
    parser.add_argument("--sealed-record", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--entry-point", required=True, help="the command a member runs from a clean clone to regenerate the run")
    parser.add_argument("--input", nargs="*", type=Path, default=[], help="pinned published inputs whose sha256 the record carries")
    parser.add_argument("--title", required=True)
    parser.add_argument("--summary", required=True, help="one paragraph: what the version is and what it supersedes")
    parser.add_argument("--task-cards", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(args.commit) != 40:
        raise SystemExit(f"--commit must be the full 40-character commit, got {args.commit!r}")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; package into a fresh directory")
    args.out.mkdir(parents=True)
    for item in args.include:
        source = args.run / item
        if source.is_dir():
            shutil.copytree(source, args.out / item)
        elif source.is_file():
            (args.out / item).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, args.out / item)
        else:
            raise SystemExit(f"{source} does not exist in the run")
        print(f"[package include] {item}", flush=True)
    reproduce = {"schema": "jwst-asset-reproduce-v1", "repository": "jwst-inspect/jwst_inspect", "commit": args.commit, "entry_point": args.entry_point,
                 "environment": "kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; Isaac Sim container /data/shared/containers/isaac-sim-6.1.0.sqsh",
                 "run_record": args.sealed_record, "inputs": [{"path": str(p), "sha256": sha256(p)} for p in args.input]}
    (args.out / "REPRODUCE.json").write_text(json.dumps(reproduce, indent=1) + "\n", encoding="utf-8")
    provenance = {"schema": "run_publication_v1", "task_cards": args.task_cards, "sealed_record": args.sealed_record, "source_run": args.run.name, "slurm_job_id": args.job,
                  "code_commit": args.commit, "included": args.include, "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n", encoding="utf-8")
    lines = [f"# {args.title}", "", args.summary, "", "## Contents", "", "- [1. Layout](#1-layout)", "- [2. Provenance](#2-provenance)", "", "## 1. Layout", ""]
    lines += [f"- **{item}:** copied verbatim from the run of record." for item in args.include]
    lines += ["", "## 2. Provenance", "", f"- **Run of record:** `{args.sealed_record}`, job {args.job}, commit `{args.commit}`.", f"- **Task cards:** {', '.join(args.task_cards)}.", "- **Regenerate:** the entry point in `REPRODUCE.json`."]
    (args.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = [p for p in args.out.rglob("*") if p.is_file()]
    print(f"[package done] out={args.out} files={len(files)} bytes={sum(p.stat().st_size for p in files)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
