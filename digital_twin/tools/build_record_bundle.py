"""Build a publication source from a spec: tracked files verbatim from one commit, subtrees of a sealed run record verified against its manifest, and REPRODUCE.json naming the commit, the record and every outside input with its sha256."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
RECORDS = Path(os.environ.get("DT_RECORDS_RUNS", "/data/groups/digital_twin/records/runs"))
SHARED_INPUT_ROOTS = tuple(os.environ.get("DT_BUNDLE_INPUT_ROOTS", "/data/shared/assets/,/data/shared/raw/,/data/shared/datasets/,/data/shared/checkpoints/").split(","))
PRIVATE = re.compile(r"/(data/scratch2?|home)/[A-Za-z0-9_.-]+/")
TEXT_SUFFIXES = (".md", ".json", ".csv", ".yaml", ".yml", ".py", ".txt")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(PACKAGE_ROOT), *args], check=True, capture_output=True, text=True).stdout


def git_bytes(commit: str, path: str) -> bytes:
    return subprocess.run(["git", "-C", str(PACKAGE_ROOT), "show", f"{commit}:digital_twin/{path}"], check=True, capture_output=True).stdout


def record_manifest(record: Path) -> dict[str, str]:
    """The record's manifest digests, refusing anything outside the records tree or without its seal."""
    if RECORDS.resolve() not in record.resolve().parents or not (record / "seal.json").is_file():
        raise SystemExit(f"refused: {record} is not a sealed record under {RECORDS}")
    with (record / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        return {row["path"]: row["sha256"] for row in csv.DictReader(handle) if row["type"] == "file"}


def build(args: argparse.Namespace) -> int:
    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    commit = git("rev-parse", args.commit).strip()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refused: {out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    record = RECORDS / spec["record"]
    digests = record_manifest(record)
    print(f"[BUNDLE start] deliverable={spec['deliverable']} commit={commit} record={record.name} manifest_files={len(digests)} out={out}", flush=True)
    rows: list[dict] = []

    def emit(name: str, data: bytes, origin: str) -> None:
        target = out / name
        if target.exists():
            raise SystemExit(f"refused: {name} is written twice")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        rows.append({"path": name, "bytes": len(data), "sha256": sha256_bytes(data), "origin": origin})

    for source, name in sorted((spec.get("tracked") or {}).items()):
        emit(name, git_bytes(commit, source), f"git:{commit}:digital_twin/{source}")
    print(f"[BUNDLE tracked] files={len(spec.get('tracked') or {})}", flush=True)
    for proof in spec.get("proof_sets") or []:
        folder = f"docs/notebooks/{proof['set']}"
        listed = git("ls-tree", "-r", "--name-only", "--full-tree", commit, "--", f"digital_twin/{folder}").split()
        if not listed:
            raise SystemExit(f"refused: commit {commit} holds no proof set {folder}")
        for path in listed:
            relative = path.removeprefix("digital_twin/")
            emit(f"{proof['to']}/{Path(relative).relative_to(folder)}", git_bytes(commit, relative), f"git:{commit}:{path}")
        print(f"[BUNDLE proof_set] {proof['set']} files={len(listed)} to={proof['to']}", flush=True)
    for subtree in spec.get("record_subtrees") or []:
        base = record / subtree["from"]
        files = sorted(path for path in base.rglob("*") if path.is_file())
        if not files:
            raise SystemExit(f"refused: {base} holds no files")
        for path in files:
            key = str(path.relative_to(record))
            data = path.read_bytes()
            if sha256_bytes(data) != digests.get(key):
                raise SystemExit(f"refused: {key} does not match the record manifest")
            emit(f"{subtree['to']}/{path.relative_to(base)}", data, f"record:{record.name}/{key}")
        print(f"[BUNDLE record] from={subtree['from']} to={subtree['to']} files={len(files)} verified against manifest.csv", flush=True)
    inputs = []
    for item in spec.get("inputs") or []:
        path = Path(item["path"])
        if not str(path).startswith(SHARED_INPUT_ROOTS):
            raise SystemExit(f"refused: input {path} is outside the shared input roots {SHARED_INPUT_ROOTS}")
        actual = sha256_file(path)
        if item.get("sha256") and actual != item["sha256"]:
            raise SystemExit(f"refused: input {path} is {actual[:16]}, the run read {item['sha256'][:16]}")
        inputs.append({"path": str(path), "sha256": actual})
    print(f"[BUNDLE inputs] {len(inputs)} verified", flush=True)
    leaks = [row["path"] for row in rows if row["path"].endswith(TEXT_SUFFIXES) and PRIVATE.search((out / row["path"]).read_text(encoding="utf-8", errors="replace"))]
    if leaks:
        raise SystemExit(f"refused: private paths in {leaks[:10]}")
    with (out / "SOURCES.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256", "origin"])
        writer.writeheader()
        writer.writerows(rows)
    reproduce = {
        "schema": "jwst-asset-reproduce-v1",
        "repository": "jwst-inspect/jwst_inspect",
        "commit": commit,
        "entry_point": spec["entry_point"].format(commit=commit) + f"; the bundle: python tools/build_record_bundle.py --spec {args.spec_relative or args.spec} --commit {commit} --out <empty directory>",
        "environment": spec["environment"],
        "run_record": str(record),
        "inputs": inputs,
        "note": args.note,
    }
    (out / "REPRODUCE.json").write_text(json.dumps(reproduce, indent=2) + "\n", encoding="utf-8")
    print(f"[BUNDLE done] deliverable={spec['deliverable']} files={len(rows) + 2} bytes={sum(row['bytes'] for row in rows)} reproduce={out / 'REPRODUCE.json'}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="bundle spec YAML (config/publication/<deliverable>.yaml)")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)
    spec_path = Path(args.spec).resolve()
    args.spec_relative = str(spec_path.relative_to(PACKAGE_ROOT)) if spec_path.is_relative_to(PACKAGE_ROOT) else ""
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
