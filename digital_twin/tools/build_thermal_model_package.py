"""Build the thermal_model publication source (G1-26): tracked files verbatim from one commit, the run of record's reports, tables and figures from its sealed record, and the derivation sources, each verified by sha256, with REPRODUCE.json naming the commit and the record."""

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

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
RECORDS = Path(os.environ.get("DT_RECORDS_RUNS", "/data/groups/digital_twin/records/runs"))
PRIVATE = re.compile(r"/(data/scratch2?|home)/")
TRACKED = {
    "docs/handoffs/thermal_model_v1/README.md": "README.md",
    "docs/methods/lumped_thermal_model_sheet.md": "model_sheet.md",
    "research/studies/materials_radiometry/findings/lumped_thermal_v1.md": "finding.md",
    "research/studies/materials_radiometry/protocols/lumped_thermal_v1.md": "protocol/lumped_thermal_v1.md",
    "config/experiments/lumped_thermal_v1.yaml": "config/lumped_thermal_v1.yaml",
    "src/dtlib/thermal.py": "code/thermal.py",
    "notebooks/experiments/materials_radiometry/lumped_thermal_v1.py": "code/lumped_thermal_v1.py",
}
RUN_SUBTREES = ("reports", "tables", "figures")
SOURCE_FILES = ("lumped_thermal_derivation_note_v1.pdf", "lumped_thermal_sources_v1.json", "lumped_thermal_two_sides_of_webb.jpg")


def sha256_of(path: Path) -> str:
    """Streamed sha256 of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(PACKAGE_ROOT), *args], check=True, capture_output=True, text=True).stdout


def git_bytes(commit: str, path: str) -> bytes:
    """One file exactly as the commit holds it."""
    return subprocess.run(["git", "-C", str(PACKAGE_ROOT), "show", f"{commit}:digital_twin/{path}"], check=True, capture_output=True).stdout


def sealed_record(record: Path) -> tuple[Path, dict[str, str]]:
    """The record root and its manifest digests, refusing anything outside the records tree or without its seal."""
    record = record.resolve()
    if RECORDS.resolve() not in record.parents or not (record / "seal.json").is_file():
        raise SystemExit(f"refused: {record} is not a sealed record under {RECORDS}")
    with (record / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        digests = {row["path"]: row["sha256"] for row in csv.DictReader(handle) if row["type"] == "file"}
    print(f"[THERMAL record] {record.name} manifest_files={len(digests)} seal={record / 'seal.json'}", flush=True)
    return record, digests


def write(out: Path, name: str, data: bytes, origin: str, rows: list[dict]) -> None:
    target = out / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    rows.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "origin": origin})


def build(args: argparse.Namespace) -> int:
    commit = git("rev-parse", args.commit).strip()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refused: {out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    record, digests = sealed_record(Path(args.record))
    run = record / "attempt" / "outputs" / "runs" / args.run
    if not (run / "reports" / "acceptance.json").is_file():
        raise SystemExit(f"refused: {run} has no reports/acceptance.json")
    acceptance = json.loads((run / "reports" / "acceptance.json").read_text(encoding="utf-8"))
    if not acceptance.get("green"):
        raise SystemExit(f"refused: run {args.run} is not green")
    print(f"[THERMAL start] commit={commit} record={record.name} run={args.run} out={out}", flush=True)
    rows: list[dict] = []
    for source, name in sorted(TRACKED.items()):
        write(out, name, git_bytes(commit, source), f"git:{commit}:digital_twin/{source}", rows)
        print(f"[THERMAL tracked] {name} bytes={rows[-1]['bytes']} from={source}", flush=True)
    proof = f"docs/notebooks/{args.proof_set}"
    listed = git("ls-tree", "-r", "--name-only", "--full-tree", commit, "--", f"digital_twin/{proof}").split()
    if not listed:
        raise SystemExit(f"refused: commit {commit} holds no proof set {proof}")
    for path in listed:
        relative = path.removeprefix("digital_twin/")
        write(out, f"notebook/{Path(relative).relative_to(proof)}", git_bytes(commit, relative), f"git:{commit}:{path}", rows)
    print(f"[THERMAL proof_set] {args.proof_set} files={len(listed)}", flush=True)
    copied = 0
    for subtree in RUN_SUBTREES:
        for path in sorted((run / subtree).rglob("*")):
            if not path.is_file():
                continue
            key = str(path.relative_to(record))
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digests.get(key):
                raise SystemExit(f"refused: {key} does not match the record manifest")
            write(out, f"run_of_record/{path.relative_to(run)}", data, f"record:{record.name}/{key}", rows)
            copied += 1
    print(f"[THERMAL run] files={copied} subtrees={RUN_SUBTREES} verified against manifest.csv", flush=True)
    derivations = RECORDS / args.study / "derivations"
    for name in SOURCE_FILES:
        path = derivations / name
        expected = (derivations / f"{name}.sha256").read_text(encoding="utf-8").split()[0]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"refused: {path} does not match its .sha256")
        write(out, f"sources/{name}", data, f"record:{args.study}/derivations/{name}", rows)
    print(f"[THERMAL sources] files={len(SOURCE_FILES)} verified against their .sha256", flush=True)
    leaks = [row["path"] for row in rows if row["path"].endswith((".md", ".json", ".csv", ".yaml", ".py")) and PRIVATE.search((out / row["path"]).read_text(encoding="utf-8", errors="replace"))]
    if leaks:
        raise SystemExit(f"refused: private paths in {leaks}")
    with (out / "SOURCES.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256", "origin"])
        writer.writeheader()
        writer.writerows(rows)
    reproduce = {
        "schema": "jwst-asset-reproduce-v1",
        "repository": "jwst-inspect/jwst_inspect",
        "commit": commit,
        "entry_point": f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && ROOT=$(python tools/allocate_attempt.py --study {args.study} --experiment lumped_thermal_v1 | tail -1) && DT_ATTEMPT_ROOT=\"$ROOT\" sbatch sbatch/run_lumped_thermal.sbatch; the bundle itself: python tools/build_thermal_model_package.py --commit {commit} --record {record} --run {args.run} --proof-set {args.proof_set} --out <empty directory>",
        "environment": "kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; cpu partition",
        "run_record": str(record),
        "inputs": [],
        "note": args.note,
    }
    (out / "REPRODUCE.json").write_text(json.dumps(reproduce, indent=2) + "\n", encoding="utf-8")
    print(f"[THERMAL done] commit={commit} files={len(rows) + 2} reproduce={out / 'REPRODUCE.json'}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--record", required=True, help="sealed run-of-record folder under the records tree")
    parser.add_argument("--run", required=True, help="run id inside the record's attempt/outputs/runs")
    parser.add_argument("--proof-set", required=True, help="proof set folder under docs/notebooks at the commit")
    parser.add_argument("--study", default="materials_radiometry")
    parser.add_argument("--out", required=True)
    parser.add_argument("--note", default="")
    return build(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
