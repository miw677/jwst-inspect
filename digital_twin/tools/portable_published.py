#!/usr/bin/env python3
"""Rewrite published evidence that names a private folder so any member can read and reproduce it (G1-28).

Proof sets under docs/notebooks/ go through the collector's own portable step: the notebook and its HTML carry ${DT_PRIVATE_SCRATCH}, ${DT_PRIVATE_SCRATCH2} and ${HOME} for home and scratch folder names, the PDF is exported again from that notebook, and the manifest keeps each file's earlier digest as source_sha256. An experiment record's attempt root that was sealed becomes the sealed record's path; every other text file is tokenized the same way. Code, configs and binaries are listed for a person to fix, never rewritten here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "tools"))
from collect_notebook_exports import portable_copy, private_names  # noqa: E402
from portable_proof import portable  # noqa: E402

PRIVATE = re.compile(r"/(?:home|data/scratch2?)/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])")
SEALED_ROOT = re.compile(r"(\broot:\s*)/data/scratch2?/[A-Za-z0-9_.-]+/digital_twin/executions/([A-Za-z0-9_.-]+)")
TEXT_SUFFIXES = {".json", ".md", ".csv", ".log", ".txt", ".html", ".ipynb"}
EVIDENCE_YAML = ("research/studies/", "docs/")
NOT_REWRITTEN = {".py", ".sh", ".sbatch", ".pdf", ".sqlite", ".nsys-rep"}


def knob(name: str, default: str) -> str:
    """Environment override with a documented default."""
    return os.environ.get(name, default)


def sha256_of(path: Path) -> str:
    """sha256 of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flagged_files(repo: Path, prefix: str) -> list[str]:
    """Tracked files under prefix whose text names a home or scratch folder."""
    done = subprocess.run(["git", "-C", str(repo), "grep", "-z", "-l", "-I", "-E", "/(home|data/scratch2?)/[A-Za-z0-9_.-]+", "--", prefix], capture_output=True, text=True)
    return sorted(filter(None, done.stdout.split("\0")))


def stage_job(set_dir: str, stage: str) -> dict:
    """Make one stage of one proof set portable into a staging folder; runs in a worker process."""
    folder = Path(set_dir)
    staging = folder.parent / f".{folder.name}.{stage}.portable"
    staging.mkdir(exist_ok=True)
    started = time.time()
    counts = portable_copy({ext: folder / f"{stage}.{ext}" for ext in ("ipynb", "html", "pdf")}, staging)
    left = private_names(staging)
    return {"set": folder.name, "stage": stage, "staging": str(staging), "counts": counts, "left": left, "elapsed_s": round(time.time() - started, 2)}


def proof_sets(repo: Path, files: list[str]) -> dict[Path, set[str]]:
    """Proof-set folders with the stages whose notebook, HTML or PDF names a private folder."""
    sets: dict[Path, set[str]] = {}
    for name in files:
        parts = Path(name).parts
        if len(parts) >= 4 and parts[1:3] == ("docs", "notebooks") and Path(name).suffix in {".ipynb", ".html"}:
            sets.setdefault(repo / Path(*parts[:4]), set()).add(Path(name).stem)
    return sets


def rewrite_set(folder: Path, results: list[dict]) -> None:
    """Install one set's portable stages and rewrite its manifest with new digests and the earlier ones kept."""
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["files"]
    by_stage = {row["stage"]: row for row in results}
    for row in rows:
        if row["stage"] not in by_stage:
            continue
        staged = Path(by_stage[row["stage"]]["staging"]) / Path(row["path"]).name
        target = folder / Path(row["path"]).name
        row.setdefault("source_sha256", row["sha256"])
        staged.replace(target)
        row["sha256"] = sha256_of(target)
        row["bytes"] = target.stat().st_size
    for row in results:
        Path(row["staging"]).rmdir()
    block = manifest.setdefault("portable", {})
    block.setdefault("replacements", {}).update({row["stage"]: row["counts"] for row in results})
    block["rule"] = "home and scratch folder names in the executed notebook and its HTML became ${HOME}, ${DT_PRIVATE_SCRATCH} and ${DT_PRIVATE_SCRATCH2}; the PDF was exported again from that notebook; source_sha256 keeps each file's digest as the run wrote it"
    block["made_portable_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    text, _ = portable(json.dumps(manifest, indent=1) + "\n")
    manifest_path.write_text(text, encoding="utf-8")


def sealed_records(group_root: Path) -> dict[str, str]:
    """attempt id to its sealed record path under the group's records/runs/."""
    records = {}
    for record in (group_root / "records/runs").glob("*/*"):
        if (record / "seal.json").is_file():
            records[record.name] = str(record.relative_to(group_root))
    return records


def rewrite_text(path: Path, records: dict[str, str]) -> tuple[int, int]:
    """Tokenize one text file; an experiment record's sealed attempt root becomes its record path. Returns (relinked, tokenized)."""
    text = path.read_text(encoding="utf-8")
    relinked = 0
    if path.suffix in {".yaml", ".yml"}:
        def relink(match: re.Match) -> str:
            nonlocal relinked
            record = records.get(match.group(2))
            if record is None:
                return match.group(0)
            relinked += 1
            return match.group(1) + record
        text = SEALED_ROOT.sub(relink, text)
    text, tokenized = portable(text)
    if path.suffix in {".json", ".ipynb"}:
        json.loads(text)
    path.write_text(text, encoding="utf-8")
    return relinked, tokenized


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=PACKAGE_ROOT.parent)
    parser.add_argument("--prefix", default=PACKAGE_ROOT.name, help="tracked folder to clean")
    parser.add_argument("--group-root", type=Path, default=Path(knob("DT_GROUP_ROOT", "/data/groups/digital_twin")))
    parser.add_argument("--workers", type=int, default=int(knob("DT_PORTABLE_WORKERS", "8")), help="parallel PDF exports; each stage is independent")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)

    files = flagged_files(args.repo, args.prefix)
    sets = proof_sets(args.repo, files)
    set_files = {str(p.relative_to(args.repo)) for p in sets}
    others = [f for f in files if not any(f.startswith(s + "/") for s in set_files)]
    print(f"portable start prefix={args.prefix} flagged={len(files)} proof_sets={len(sets)} stages={sum(map(len, sets.values()))} other_files={len(others)} workers={args.workers}", flush=True)

    started, results = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(stage_job, str(folder), stage) for folder, stages in sorted(sets.items()) for stage in sorted(stages)]
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            results.append(row)
            print(f"[{index}/{len(futures)}] {row['set']}/{row['stage']} ipynb={row['counts']['ipynb']} html={row['counts']['html']} left={row['left'] or 0} elapsed_s={row['elapsed_s']} throughput_per_min={index / max(time.time() - started, 1e-9) * 60:.1f}", flush=True)
    left = [row for row in results if row["left"]]
    if left:
        raise SystemExit(f"refused: {len(left)} stage(s) still name private folders {[(r['set'], r['stage'], r['left']) for r in left][:5]}; staging kept beside each set")
    for folder in sorted(sets):
        rewrite_set(folder, [row for row in results if row["set"] == folder.name])

    records = sealed_records(args.group_root)
    rewritten, skipped = [], []
    for name in others:
        path = args.repo / name
        is_config = path.suffix in {".yaml", ".yml"} and not any(name.startswith(f"{args.prefix}/{p}") for p in EVIDENCE_YAML)
        if path.suffix in NOT_REWRITTEN or is_config or (path.suffix not in TEXT_SUFFIXES | {".yaml", ".yml"}):
            skipped.append(name)
            continue
        relinked, tokenized = rewrite_text(path, records)
        rewritten.append({"path": name, "relinked_to_record": relinked, "tokenized": tokenized})
        print(f"text {name} relinked_to_record={relinked} tokenized={tokenized}", flush=True)
    report = {"prefix": args.prefix, "proof_sets": len(sets), "stages": results, "text_files": rewritten, "left_for_a_person": skipped, "elapsed_s": round(time.time() - started, 1), "workers": args.workers}
    args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"portable done sets={len(sets)} stages={len(results)} text_files={len(rewritten)} left_for_a_person={len(skipped)} elapsed_s={report['elapsed_s']} report={args.report}", flush=True)
    for name in skipped:
        print(f"  person: {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
