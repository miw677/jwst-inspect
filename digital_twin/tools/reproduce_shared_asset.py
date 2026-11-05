#!/usr/bin/env python3
"""Check, as any member, that a published Group 1 asset version loads and names a reproduction this account can follow.

For each version it verifies every file against the version's own manifest, composes every top-level USD stage and
counts layers that do not resolve, and reads REPRODUCE.json: its commit against canonical main in the member's clone,
its pinned inputs against their sha256 (naming each that changed), and its run record (a sealed record this account can
read or a folder its seal covers, a completed Slurm job, or a commit). One CSV row per version and a JSON sidecar naming
the clone's commit and whether it was clean are written to the output directory; `entry` prints the command a member
runs to rebuild the version.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PRIVATE = re.compile(r"^(/home/|/data/scratch2?/)")
FIELDS = ("deliverable", "version", "files", "bytes", "manifest_ok", "manifest_bad", "usd_stages", "usd_prims", "usd_unresolved", "reproduce", "commit_state", "inputs_ok", "inputs_bad", "run_record", "run_record_state", "verdict")


def knobs() -> dict[str, object]:
    """Asset root, group, canonical ref and hashing chunk; each is an environment knob with a documented default."""
    return {
        "assets_root": Path(os.environ.get("DT_ASSETS_ROOT", "/data/shared/assets")),
        "group": os.environ.get("DT_REPRODUCE_GROUP", "digital_twin"),
        "canonical_ref": os.environ.get("DT_REPRODUCE_CANONICAL_REF", "canonical/main"),
        "records_root": Path(os.environ.get("DT_REPRODUCE_RECORDS_ROOT", "/data/groups")),
        "chunk_bytes": int(os.environ.get("DT_REPRODUCE_CHUNK_BYTES", str(8 * 2**20))),
        "native_modules": set(os.environ.get("DT_REPRODUCE_NATIVE_MODULES", "OmniPBR.mdl,OmniPBR_ClearCoat.mdl,OmniSurface.mdl,pbr.mdl").split(",")),
    }


def sha256(path: Path, chunk: int) -> str:
    """The file's sha256, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def current_versions(settings: dict[str, object], specs: list[str]) -> list[Path]:
    """The current version directory of each named deliverable, or of every deliverable in the group."""
    group_root = settings["assets_root"] / settings["group"]
    names = specs or sorted(p.name for p in group_root.iterdir() if (p / "current").exists())
    return [(group_root / name / "current").resolve() for name in names]


def check_manifest(version: Path, chunk: int) -> tuple[int, int, int, list[str]]:
    """Files, bytes, files matching and the paths that do not match the version's PUBLICATION_MANIFEST.csv."""
    manifest = version / "PUBLICATION_MANIFEST.csv"
    if not manifest.is_file():
        return 0, 0, 0, ["PUBLICATION_MANIFEST.csv absent"]
    with manifest.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    good, bad, total = 0, [], 0
    for row in rows:
        path = version / row["path"]
        total += int(row["bytes"])
        if path.is_file() and path.stat().st_size == int(row["bytes"]) and sha256(path, chunk) == row["sha256"]:
            good += 1
        else:
            bad.append(row["path"])
    return len(rows), total, good, bad


def check_usd(version: Path, native_modules: set[str]) -> tuple[int, int, list[str]]:
    """Stages composed, prims traversed, and asset paths that are unresolved or reach into a home or scratch folder, across the version's top-level USD files; renderer-native material modules resolve in the renderer and are not counted."""
    from pxr import Usd, UsdUtils  # noqa: PLC0415

    stages, prims, unresolved = 0, 0, []
    for layer in sorted(p for p in version.iterdir() if p.suffix in {".usd", ".usda", ".usdc"}):
        stage = Usd.Stage.Open(str(layer))
        if stage is None:
            unresolved.append(f"{layer.name}: does not open")
            continue
        stages += 1
        prims += sum(1 for _ in stage.Traverse())
        layers, assets, missing = UsdUtils.ComputeAllDependencies(str(layer))
        unresolved.extend(f"{layer.name}: {m}" for m in missing if Path(m).name not in native_modules)
        resolved = [dep.realPath if hasattr(dep, "realPath") else str(dep) for dep in layers] + [str(a) for a in assets]
        unresolved.extend(f"{layer.name}: private {dep}" for dep in resolved if PRIVATE.match(dep or ""))
    return stages, prims, unresolved


def commit_state(clone: Path, commit: str, ref: str) -> str:
    """Whether the commit is on the canonical ref of the member's clone, present but unmerged, or absent."""
    git = ["git", "-C", str(clone)]
    if subprocess.run([*git, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode:
        return "absent"
    return "on_main" if subprocess.run([*git, "merge-base", "--is-ancestor", commit, ref], capture_output=True).returncode == 0 else "unmerged"


def run_record_state(record: str, records_root: Path) -> str:
    """Whether this account can read the run record the reproduction cites, naming a folder inside a sealed record as such."""
    if record.startswith("slurm:"):
        out = subprocess.run(["sacct", "-j", record.split(":", 1)[1], "-X", "-n", "-o", "State"], capture_output=True, text=True).stdout.split()
        return f"slurm_{out[0].lower()}" if out else "slurm_unknown"
    if record.startswith("git:"):
        return "git_commit"
    path = Path(record)
    try:
        if not path.exists():
            return "absent"
    except PermissionError:
        # a member outside the record's group cannot even look it up, which is the reading the verdict is about
        return "unreadable"
    if not os.access(path, os.R_OK | os.X_OK):
        return "unreadable"

    def sealed(folder: Path) -> bool:
        return (folder / "seal.json").is_file() and os.access(folder / "seal.json", os.R_OK)

    if sealed(path):
        return "sealed_readable"
    # a record cited by a folder its seal covers (attempt/ of a sealed attempt) is that sealed record
    if path.is_relative_to(records_root):
        for parent in path.parents:
            if parent == records_root or not parent.is_relative_to(records_root):
                break
            if sealed(parent):
                return "sealed_subfolder_readable"
    return "unreadable"


def check_version(version: Path, clone: Path, settings: dict[str, object]) -> dict[str, object]:
    """One row for one version, printing each stage as it runs."""
    deliverable = version.parent.parent.name
    print(f"[{deliverable} {version.name}] verifying manifest", flush=True)
    files, total, good, bad = check_manifest(version, settings["chunk_bytes"])
    stages, prims, unresolved = check_usd(version, settings["native_modules"])
    row = {"deliverable": deliverable, "version": version.name, "files": files, "bytes": total, "manifest_ok": good, "manifest_bad": ";".join(bad[:5]),
           "usd_stages": stages, "usd_prims": prims, "usd_unresolved": ";".join(unresolved[:5]), "reproduce": "absent", "commit_state": "", "inputs_ok": "", "inputs_bad": "", "run_record": "", "run_record_state": ""}
    reproduce = version / "REPRODUCE.json"
    if reproduce.is_file():
        doc = json.loads(reproduce.read_text(encoding="utf-8"))
        inputs = doc.get("inputs", [])
        changed = [item["path"] for item in inputs if not (Path(item["path"]).is_file() and sha256(Path(item["path"]), settings["chunk_bytes"]) == item["sha256"])]
        row.update({"reproduce": "present", "commit_state": commit_state(clone, doc["commit"], settings["canonical_ref"]), "inputs_ok": f"{len(inputs) - len(changed)}/{len(inputs)}",
                    "inputs_bad": ";".join(changed), "run_record": doc["run_record"], "run_record_state": run_record_state(doc["run_record"], settings["records_root"])})
    loads = files > 0 and good == files and not unresolved
    reproducible = row["reproduce"] == "present" and row["commit_state"] == "on_main" and not row["inputs_bad"] and row["run_record_state"] in {"sealed_readable", "sealed_subfolder_readable", "slurm_completed", "git_commit"}
    row["verdict"] = "REPRODUCIBLE" if loads and reproducible else ("LOADS" if loads else "FAILS")
    print(f"[{deliverable} {version.name}] files={good}/{files} usd_stages={stages} prims={prims} unresolved={len(unresolved)} reproduce={row['reproduce']} commit={row['commit_state']} inputs={row['inputs_ok']} record={row['run_record_state']} verdict={row['verdict']}", flush=True)
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    load = sub.add_parser("load", help="check that versions load and name a reproduction this account can follow")
    load.add_argument("deliverables", nargs="*", help="deliverable names; every current version of the group when omitted")
    load.add_argument("--clone", type=Path, default=Path(__file__).resolve().parents[2], help="the member's clone, whose canonical remote judges commits")
    load.add_argument("--out", type=Path, required=True)
    entry = sub.add_parser("entry", help="print the rebuild command a version's REPRODUCE.json names")
    entry.add_argument("deliverable")
    args = parser.parse_args(argv)
    settings = knobs()
    if args.command == "entry":
        version = current_versions(settings, [args.deliverable])[0]
        doc = json.loads((version / "REPRODUCE.json").read_text(encoding="utf-8"))
        print(f"{args.deliverable} {version.name} commit={doc['commit']}\n{doc['entry_point']}\nenvironment: {doc['environment']}")
        return 0
    subprocess.run(["git", "-C", str(args.clone), "fetch", "-q", "canonical"], check=True)
    versions = current_versions(settings, args.deliverables)
    print(f"checking {len(versions)} current versions as {os.environ.get('USER', 'unknown')} clone={args.clone}", flush=True)
    rows = [check_version(v, args.clone, settings) for v in versions]
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    table = args.out / f"reproduce_{settings['group']}_{stamp}.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("REPRODUCIBLE", "LOADS", "FAILS")}
    dirty = subprocess.run(["git", "-C", str(args.clone), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.splitlines()
    sidecar = {"schema": "dt-reproduce-check-v1", "account": os.environ.get("USER"), "clone": args.clone.name if args.clone.name else str(args.clone), "clone_head": subprocess.run(["git", "-C", str(args.clone), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               "clone_modified_files": len(dirty), "checked_utc": stamp, "versions": len(rows), "counts": counts, "table": table.name}
    table.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {table} versions={len(rows)} {counts}")
    return 1 if counts["FAILS"] else 0


if __name__ == "__main__":
    sys.exit(main())
