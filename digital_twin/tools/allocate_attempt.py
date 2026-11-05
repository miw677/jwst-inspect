#!/usr/bin/env python3
"""Allocate one unique private attempt root for an experiment before any execution writes."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import yaml


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


PROTECTED_ROOTS = tuple(
    Path(item)
    for item in knob(
        "DT_PROTECTED_ROOTS",
        "/data/groups/digital_twin,/data/shared/assets,/data/scratch/_preservation",
    ).split(",")
)


def refuse_protected(path: Path, label: str) -> None:
    """Fail when a path resolves into shared source, retained records, releases, or the historical root."""
    resolved = path.resolve()
    for root in PROTECTED_ROOTS:
        if resolved == root or root in resolved.parents:
            raise SystemExit(f"refusing {label}={resolved}: inside protected root {root}")


def git_identity(package_root: Path) -> dict:
    """Commit and cleanliness of the personal checkout, or the commit the publisher materialized into a published group root."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=package_root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=package_root, capture_output=True, text=True, check=True).stdout.strip() != ""
    except (subprocess.CalledProcessError, FileNotFoundError):
        generation = package_root / "SOURCE_GENERATION.json"
        if generation.is_file():
            return {"commit": json.loads(generation.read_text())["commit"], "dirty": False, "published_tree": str(package_root)}
        return {"commit": "not_recorded", "dirty": None}
    return {"commit": head, "dirty": dirty}


def main() -> int:
    """Allocate the attempt and write its record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--package-root", type=Path, default=Path(knob("DT_PACKAGE_ROOT", str(Path(__file__).resolve().parents[1]))))
    # /data/scratch shares a nearly full pool with the team trees, so new attempts go to scratch2 unless JWST_SCRATCH_ROOT names another area
    parser.add_argument("--executions-root", type=Path, default=Path(knob("DT_EXECUTIONS_ROOT", f"{os.environ.get('JWST_SCRATCH_ROOT') or '/data/scratch2'}/{getpass.getuser()}/digital_twin/executions")))
    parser.add_argument("--input", action="append", default=[], help="explicit input path; recorded with its sha256 when it is a file")
    args = parser.parse_args()

    package_root = args.package_root.resolve()
    # a published group root is read, never written, so a member allocates from it; only a writable checkout inside a protected root is refused
    if not (package_root / "SOURCE_GENERATION.json").is_file():
        refuse_protected(package_root, "package_root")
    refuse_protected(Path.cwd(), "cwd")
    refuse_protected(args.executions_root, "executions_root")
    registry = yaml.safe_load((package_root / "research/registry.yaml").read_text(encoding="utf-8"))
    if args.study not in {s["id"] for s in registry["studies"]}:
        raise SystemExit(f"unknown study {args.study}")
    definition = package_root / "research/studies" / args.study / "experiments" / f"{args.experiment}.yaml"
    if not definition.is_file():
        raise SystemExit(f"experiment definition missing: {definition}")
    experiment = yaml.safe_load(definition.read_text(encoding="utf-8"))
    protocol = package_root / "research/studies" / args.study / "protocols" / f"{experiment['protocol']}.md"
    if not protocol.is_file():
        raise SystemExit(f"protocol missing: {protocol}")

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attempt_id = f"{args.experiment}__{stamp}__{getpass.getuser()}__{secrets.token_hex(3)}"
    root = args.executions_root / attempt_id
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir(mode=0o700)
    for sub in ("outputs", "logs", "checkpoints", "heartbeats"):
        (root / sub).mkdir(mode=0o700)
    inputs = []
    for item in args.input:
        path = Path(item)
        record = {"path": str(path), "exists": path.exists()}
        if path.is_file():
            record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            record["bytes"] = path.stat().st_size
        inputs.append(record)
    attempt = {
        "schema": "digital-twin-attempt-v1",
        "attempt_id": attempt_id,
        "study": args.study,
        "experiment": args.experiment,
        "protocol": experiment["protocol"],
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "definition_sha256": hashlib.sha256(definition.read_bytes()).hexdigest(),
        "owner": getpass.getuser(),
        "allocated_utc": stamp,
        "package_root": str(package_root),
        "source": git_identity(package_root),
        "inputs": inputs,
        "write_roots": {sub: str(root / sub) for sub in ("outputs", "logs", "checkpoints", "heartbeats")},
        "state": "incoming",
    }
    (root / "attempt.json").write_text(json.dumps(attempt, indent=2) + "\n", encoding="utf-8")
    print(f"[ATTEMPT allocated] id={attempt_id} root={root} study={args.study} experiment={args.experiment} commit={attempt['source']['commit'][:12]} dirty={attempt['source']['dirty']}", flush=True)
    print(str(root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
