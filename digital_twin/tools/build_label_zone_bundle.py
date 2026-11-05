#!/usr/bin/env python3
"""Build a G1-03 label and zone contract bundle: a revision carries the previous bundle's run of record and trajectory byte for byte; a new version takes them from its own sealed run of record and writes the asset's REPRODUCE.json; both add the committed contract, README and a provenance record of every file."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT = "digital_twin/interface/v2/label_zone_contract_v1.yaml"
REPLACED = ("README.md", "provenance.json", "PUBLICATION.json", "PUBLICATION_MANIFEST.csv", "REPRODUCE.json")
TRAJECTORY = ("encounter_trajectory.csv", "encounter_trajectory.manifest.json")
REPOSITORY = "jwst-inspect/jwst_inspect"
ENVIRONMENT = "kernel jwst-dt from the shared Miniforge; pins in environment/jwst-dt.requirements.lock"


def sha256(data: bytes) -> str:
    """Digest of a byte string."""
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> str:
    """One git answer from the repository this tool sits in."""
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def committed(repo_path: str, commit: str) -> bytes:
    """The committed bytes of one repository file, refusing a working copy that differs."""
    blob = subprocess.run(["git", "show", f"{commit}:{repo_path}"], cwd=REPO_ROOT, capture_output=True, check=True).stdout
    if (REPO_ROOT / repo_path).read_bytes() != blob:
        raise SystemExit(f"{repo_path} differs from its committed bytes at {commit[:12]}; commit it before bundling")
    return blob


def write(out: Path, rel: str, data: bytes, files: list[dict], **origin: str) -> None:
    """Write one bundle file and its provenance row."""
    target = out / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    if target.read_bytes() != data:
        raise SystemExit(f"{rel} did not write byte for byte")
    files.append({"path": rel, "bytes": len(data), "sha256": sha256(data), **origin})


def version_pin(path: Path) -> dict:
    """An input pinned through its version's publication record, as the asset gate reads it."""
    version = path.parent if path.is_file() else path
    publication = version / "PUBLICATION.json"
    if not publication.is_file():
        raise SystemExit(f"{path} is not inside a published version")
    return {"path": str(publication), "sha256": sha256(publication.read_bytes())}


def from_run_record(record_root: Path, doc: dict, previous: Path, out: Path, files: list[dict]) -> tuple[dict, list[dict]]:
    """Copy a new version's run of record and trajectory from its sealed record, relocating the candidate scene's run-local sublayer to its sibling."""
    evidence = doc["evidence"]["run_of_record"]
    attempt = record_root / "attempt"
    run_dir = attempt / "outputs" / "runs" / evidence["run"]
    if not run_dir.is_dir():
        raise SystemExit(f"run {evidence['run']} is not in the sealed record {record_root}")
    relocated = []
    for rel in sorted(p.relative_to(previous).as_posix() for p in (previous / "run").rglob("*") if p.is_file()):
        name = rel.removeprefix("run/")
        source = next((path for path in (run_dir / name, run_dir / "reports" / name) if path.is_file()), None)
        if source is None:
            raise SystemExit(f"the sealed run of record has no {name}, which the bundle carries")
        data = source.read_bytes()
        if name == "scene_zones_v2_candidate.usda":
            # the run composed its zones from a run-local path; the bundle composes the sibling copy it carries
            local = f"@{run_dir}/zones_v2.usda@".encode()
            if data.count(local) != 1:
                raise SystemExit(f"{name} does not compose {run_dir}/zones_v2.usda exactly once")
            moved = data.replace(local, b"@./zones_v2.usda@")
            relocated.append({"path": rel, "run_sha256": sha256(data), "published_sha256": sha256(moved), "change": "its zones_v2.usda sublayer, an absolute path in the run of record, points at the sibling ./zones_v2.usda; nothing else changes"})
            data = moved
        write(out, rel, data, files, record=str(record_root), source=source.relative_to(record_root).as_posix())
    for name in TRAJECTORY:
        source = attempt / "inputs" / name
        if not source.is_file():
            raise SystemExit(f"the sealed record has no trajectory input {name}")
        write(out, f"trajectory/{name}", source.read_bytes(), files, record=str(record_root), source=source.relative_to(record_root).as_posix())
    acceptance = json.loads((run_dir / "reports" / "acceptance.json").read_text(encoding="utf-8"))
    gates = f"{acceptance['passed_gates']} of {acceptance['gates']} PASS"
    if not acceptance["green"] or gates != evidence["gates"]:
        raise SystemExit(f"the sealed run of record reads {gates}, the contract {evidence['gates']}")
    return {"attempt": evidence["attempt"], "run": evidence["run"], "job": str(evidence["job"]), "gates": gates, "record": str(record_root)}, relocated


def reproduce(doc: dict, commit: str, record: dict) -> dict:
    """The asset's REPRODUCE.json: the clean-clone command, the pinned inputs and the sealed run it reproduces."""
    trajectory, inspector = doc["clearance"]["trajectory"], doc["clearance"]["inspector"]
    solver_branch = trajectory["source"].rsplit("solver branch ", 1)[-1]
    entry = (f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && export DT_ATTEMPT_ROOT=$(python tools/allocate_attempt.py --study semantics_zones_anomalies --experiment labels_and_zones_v2 | tail -1) && "
             f"DT_V2_RELEASE={doc['target']['scene']} DT_V2_ENCOUNTER={trajectory['interval_records']} DT_V2_ENCOUNTER_BRANCH={solver_branch} DT_V2_INSPECTOR={inspector['scene']} DT_V2_INSPECTOR_BODY={inspector['body_prim']} "
             "sbatch --cpus-per-task=16 --mem=32G sbatch/run_labels_and_zones_v2.sbatch")
    inputs = [version_pin(Path(doc["target"]["scene"])), version_pin(Path(inspector["scene"]))]
    return {"schema": "jwst-asset-reproduce-v1", "repository": REPOSITORY, "commit": commit, "entry_point": entry, "environment": ENVIRONMENT,
            "run_record": record["record"], "inputs": inputs, "slurm_job": record["job"], "encounter_record": trajectory["interval_records"]}


def main(argv: list[str] | None = None) -> int:
    """Assemble the bundle directory and write its provenance record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True, help="published previous contract bundle root")
    parser.add_argument("--out", type=Path, required=True, help="empty staging directory under the account's scratch")
    parser.add_argument("--asset", required=True, help="asset path of the new bundle under /data/shared/assets/digital_twin")
    parser.add_argument("--readme", required=True, help="repository path of the bundle README")
    parser.add_argument("--run-code-commit", required=True, help="the commit the run of record executed at")
    parser.add_argument("--status", required=True, help="what is frozen and on which request")
    parser.add_argument("--contract", default=CONTRACT, help="repository path of the contract the bundle carries")
    parser.add_argument("--run-record", type=Path, help="sealed record of a new version's run of record; without it the previous run of record is carried")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"staging directory {args.out} is not empty")
    started = time.time()
    branch, commit = git("rev-parse", "--abbrev-ref", "HEAD"), git("rev-parse", "HEAD")
    print(f"[LZ BUNDLE start] asset={args.asset} previous={args.previous} run_record={args.run_record} out={args.out} branch={branch} commit={commit[:12]}", flush=True)
    previous = json.loads((args.previous / "provenance.json").read_text(encoding="utf-8"))
    contract = committed(args.contract, commit)
    readme = committed(args.readme, commit)
    published = f"/data/shared/assets/digital_twin/{args.asset}"
    if f"asset: {published}\n".encode() not in contract:
        raise SystemExit(f"the committed contract does not name {published} under published")
    contract_name = Path(args.contract).name
    args.out.mkdir(parents=True, exist_ok=True)
    files: list[dict] = []
    if args.run_record is None:
        for source in sorted(p for p in args.previous.rglob("*") if p.is_file()):
            rel = source.relative_to(args.previous).as_posix()
            if rel in REPLACED or (rel.startswith("label_zone_contract_v") and rel.endswith(".yaml")):
                continue
            write(args.out, rel, source.read_bytes(), files, **{"from": previous.get("asset", args.previous.name)})
        run = {key: previous[key] for key in ("attempt", "run", "job", "gates")}
        relocated = previous.get("relocated", [])
    else:
        run, relocated = from_run_record(args.run_record, yaml.safe_load(contract), args.previous, args.out, files)
        (args.out / "REPRODUCE.json").write_text(json.dumps(reproduce(yaml.safe_load(contract), commit, run), indent=1) + "\n", encoding="utf-8")
    carried = len(files)
    for rel, data, repo_path in ((contract_name, contract, args.contract), ("README.md", readme, args.readme)):
        write(args.out, rel, data, files, repo_path=repo_path, commit=commit)
    print(f"[LZ BUNDLE carried] files={carried} from={args.run_record or args.previous.name} contract={contract_name} contract_sha256={sha256(contract)} relocated={len(relocated)}", flush=True)
    record = {
        "schema": previous["schema"], "asset": args.asset, "task_card": previous.get("task_card", "G1-03"), "contract": contract_name, "contract_sha256": sha256(contract),
        **run, "code_commit": commit, "branch": branch, "run_code_commit": args.run_code_commit,
        "supersedes": previous.get("asset", args.previous.name), "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "built_by": getpass.getuser(),
        "status": args.status, "relocated": relocated, "files": sorted(files, key=lambda r: r["path"]),
    }
    (args.out / "provenance.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"[LZ BUNDLE done] files={len(files)} provenance={args.out / 'provenance.json'} elapsed_s={time.time() - started:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
