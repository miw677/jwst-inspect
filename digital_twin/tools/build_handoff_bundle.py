#!/usr/bin/env python3
"""Build a Group 1 handoff bundle revision: the previous bundle byte for byte, committed repository files and run artifacts added, and a provenance record of every file."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_FROM_PREVIOUS = ("PUBLICATION.json", "PUBLICATION_MANIFEST.csv", "provenance.json", "README.md", "REPRODUCE.json")
BYTECODE = ("__pycache__", ".pyc")
COMPANION_ROOT = Path("/data/shared/assets/digital_twin")
PRIVATE = re.compile(r"/(?:data/scratch2?|home)/[A-Za-z0-9_.-]+")
TEXT_SUFFIXES = (".json", ".yaml", ".yml", ".md", ".csv", ".py", ".txt")
STRUCTURED_SUFFIXES = (".json", ".yaml", ".yml", ".csv")
LEGACY_MAP = Path("/data/shared/assets/LEGACY_PATHS.csv")


def legacy_pattern() -> re.Pattern | None:
    """The retired flat asset paths the shared map lists, which a published structured file may not name."""
    if not LEGACY_MAP.is_file():
        return None
    import csv
    olds = sorted({row["old_path"] for row in csv.DictReader(LEGACY_MAP.open(encoding="utf-8")) if row.get("old_path")}, key=len, reverse=True)
    return re.compile("|".join(re.escape(f"{COMPANION_ROOT.parent}/{old}") + r"(?![A-Za-z0-9_])" for old in olds)) if olds else None


LEGACY = legacy_pattern()


def held(value) -> bool:
    """Whether a provenance value names a private folder or a retired asset alias."""
    return isinstance(value, str) and bool(PRIVATE.search(value) or (LEGACY and LEGACY.search(value)))


def sha256(path: Path) -> str:
    """Digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    """One git answer from the repository this tool sits in."""
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def committed_bytes(repo_path: str, commit: str) -> bytes:
    """The committed byte stream of one repository file, refusing a file whose working copy differs."""
    blob = subprocess.run(["git", "show", f"{commit}:{repo_path}"], cwd=REPO_ROOT, capture_output=True, check=True).stdout
    if (REPO_ROOT / repo_path).read_bytes() != blob:
        raise SystemExit(f"{repo_path} differs from its committed bytes at {commit[:12]}; commit it before bundling")
    return blob


def pair(text: str) -> tuple[str, str]:
    """Split a source=destination argument."""
    source, _, destination = text.partition("=")
    if not destination:
        raise SystemExit(f"expected source=destination, got {text!r}")
    return source, destination


def is_bytecode(rel: str) -> bool:
    """Whether a carried path is interpreter bytecode rather than a published file."""
    return BYTECODE[0] in rel.split("/") or rel.endswith(BYTECODE[1])


def source_drift(row: dict, commit: str) -> str | None:
    """How a carried file's repository source reads at the building commit: None when identical, else 'differs' or 'absent'."""
    repo_path = row.get("repo_path")
    if not repo_path:
        return None
    shown = subprocess.run(["git", "show", f"{commit}:{repo_path}"], cwd=REPO_ROOT, capture_output=True)
    if shown.returncode:
        return "absent"
    return None if hashlib.sha256(shown.stdout).hexdigest() == row.get("sha256") else "differs"


def carried_row(row: dict, previous_asset: str) -> dict:
    """A carried file's provenance row, naming the bundle it came from; a field that names a private folder or a retired asset alias stays in that bundle's record."""
    out = {k: v for k, v in row.items() if not held(v)}
    kept_back = sorted(set(row) - set(out))
    out["carried_from"] = previous_asset
    if kept_back:
        out["history_fields_in_previous"] = kept_back
    return out


def private_findings(root: Path) -> list[str]:
    """Text files of the staged bundle that name a private folder, and structured files that name a retired asset alias."""
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix not in TEXT_SUFFIXES:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        out += [f"{p.relative_to(root).as_posix()}: {m}" for m in sorted(set(PRIVATE.findall(text)))]
        if LEGACY and p.suffix in STRUCTURED_SUFFIXES:
            out += [f"{p.relative_to(root).as_posix()}: retired alias {m}" for m in sorted({x.group(0) for x in LEGACY.finditer(text)})]
    return out


def main(argv: list[str] | None = None) -> int:
    """Assemble the bundle directory and write its provenance record."""
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("--previous", type=Path, required=True, help="published previous bundle root")
    parser.add_argument("--out", type=Path, required=True, help="empty staging directory under the account's scratch")
    parser.add_argument("--asset", required=True, help="asset name of the new revision")
    parser.add_argument("--readme", required=True, help="repository path of the bundle README")
    parser.add_argument("--repo", action="append", default=[], help="repo_path=bundle_path, a committed repository file")
    parser.add_argument("--run", action="append", default=[], help="source_path=bundle_path, a run artifact")
    parser.add_argument("--run-note", default="", help="attempt, job and proof set the run artifacts come from")
    parser.add_argument("--status", required=True, help="what is frozen and on which requests")
    parser.add_argument("--keep", action="append", default=[], help="bundle_path=reason, carry a file byte for byte although its repository source changed")
    parser.add_argument("--companion", action="append", default=[], help="a published asset under the group's shared assets this revision is read with, recorded from its PUBLICATION.json")
    parser.add_argument("--retire-companion", action="append", default=[], help="a companion of the previous revision this one no longer names")
    parser.add_argument("--drop", action="append", default=[], help="bundle_path=reason, a file of the previous revision this one does not carry")
    parser.add_argument("--reproduce-entry", help="the command a member runs from a clean clone to rebuild this revision; writes REPRODUCE.json")
    parser.add_argument("--environment", default="", help="interpreter and pins the entry point runs with")
    parser.add_argument("--run-record", default="", help="sealed record or git:<commit> the bundle's files come from")
    parser.add_argument("--input", action="append", default=[], type=Path, help="an outside input recorded with its digest in REPRODUCE.json")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"staging directory {args.out} is not empty")
    started = time.time()
    branch, commit = git("rev-parse", "--abbrev-ref", "HEAD"), git("rev-parse", "HEAD")
    print(f"[BUNDLE start] asset={args.asset} previous={args.previous} out={args.out} branch={branch} commit={commit[:12]}", flush=True)
    previous = json.loads((args.previous / "provenance.json").read_text(encoding="utf-8"))
    previous_rows = {row["path"]: row for row in previous["files"]}
    companions = dict(previous.get("companions", {}))
    for name in args.retire_companion:
        if companions.pop(name, None) is None:
            raise SystemExit(f"--retire-companion {name} is not a companion of {previous['asset']}")
    for name in args.companion:
        root = COMPANION_ROOT / name
        publication = json.loads((root / "PUBLICATION.json").read_text(encoding="utf-8"))
        companions[name] = {"path": str(root), "publication": publication["request_id"]}
        print(f"[BUNDLE companion] {name} publication={publication['request_id']}", flush=True)
    passed = {pair(t)[1] for t in args.repo + args.run} | {"README.md"}
    keep = dict(pair(t) for t in args.keep)
    drop = dict(pair(t) for t in args.drop)
    missing = sorted(p for p in drop if not (args.previous / p).is_file())
    if missing:
        raise SystemExit(f"--drop names files the previous revision does not hold: {', '.join(missing)}")
    carried, dropped, stale = [], [], []
    for source in sorted(p for p in args.previous.rglob("*") if p.is_file()):
        rel = source.relative_to(args.previous).as_posix()
        if rel in SKIP_FROM_PREVIOUS:
            continue
        if rel in drop:
            dropped.append({"path": rel, "reason": drop[rel]})
            print(f"[BUNDLE drop] {rel} reason={drop[rel]}", flush=True)
            continue
        if is_bytecode(rel):
            dropped.append({"path": rel, "reason": "interpreter bytecode, not a published file"})
            print(f"[BUNDLE drop] {rel} reason=bytecode", flush=True)
            continue
        row = dict(previous_rows.get(rel, {"path": rel, "bytes": source.stat().st_size, "sha256": sha256(source)}))
        drift = None if rel in passed else source_drift(row, commit)
        if drift == "differs" and rel not in keep:
            stale.append(f"{rel} (source {row['repo_path']} differs at {commit[:12]} from the copy bundled at {str(row.get('commit', ''))[:12]})")
        elif drift == "differs":
            row["kept_although_source_changed"] = keep[rel]
            print(f"[BUNDLE keep] {rel} reason={keep[rel]}", flush=True)
        elif drift == "absent":
            print(f"[BUNDLE carry] {rel} source {row['repo_path']} is not at {commit[:12]}; carried from {row.get('branch', '')} {str(row.get('commit', ''))[:12]}", flush=True)
        carried.append((source, rel, row))
    if stale:
        raise SystemExit("carried files whose repository source changed; pass each with --repo or --keep it with a reason: " + "; ".join(stale))
    unused = sorted(set(keep) - {rel for _, rel, row in carried if "kept_although_source_changed" in row})
    if unused:
        raise SystemExit(f"--keep names files whose source did not change or that are not carried: {', '.join(unused)}")
    args.out.mkdir(parents=True, exist_ok=True)
    files = []
    for source, rel, row in carried:
        target = args.out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        row = carried_row(row, previous["asset"])
        row["changed_from_previous"] = False
        row["new"] = False
        files.append(row)
    print(f"[BUNDLE previous] carried={len(files)} dropped={len(dropped)} from={previous['asset']}", flush=True)

    def changed(bundle_path: str, digest: str) -> bool:
        """Whether a file replaces a previous one with different bytes."""
        return bundle_path in previous_rows and previous_rows[bundle_path].get("sha256") != digest

    added = []
    for repo_path, bundle_path in [pair(t) for t in args.repo] + [(args.readme, "README.md")]:
        blob = committed_bytes(repo_path, commit)
        target = args.out / bundle_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
        added.append({"path": bundle_path, "repo_path": repo_path, "branch": branch, "commit": commit, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "changed_from_previous": changed(bundle_path, hashlib.sha256(blob).hexdigest()), "new": bundle_path not in previous_rows})
    for source_path, bundle_path in [pair(t) for t in args.run]:
        source = Path(source_path)
        target = args.out / bundle_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        added.append({"path": bundle_path, "source": str(source), "run": args.run_note, "bytes": source.stat().st_size, "sha256": sha256(source), "changed_from_previous": changed(bundle_path, sha256(source)), "new": bundle_path not in previous_rows})
    replaced = {row["path"] for row in added}
    files = [row for row in files if row["path"] not in replaced] + added
    for row in files:
        on_disk = args.out / row["path"]
        if sha256(on_disk) != row["sha256"]:
            raise SystemExit(f"{row['path']} in the staging directory does not match its recorded digest")
    record = {
        "schema": "dt-handoff-bundle-v1", "asset": args.asset, "group": previous.get("group", "digital_twin"), "supersedes": previous["asset"],
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "built_by": getpass.getuser(), "status": args.status,
        "dropped_from_previous": dropped, "companions": companions, "files": sorted(files, key=lambda r: r["path"]),
    }
    (args.out / "provenance.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    if args.reproduce_entry:
        # the previous bundle's manifest is an outside input beside any named with --input; run artifacts come from the sealed records the run note names
        outside = [*args.input, args.previous / "PUBLICATION_MANIFEST.csv"]
        inputs = [{"path": str(p), "sha256": sha256(p)} for p in dict.fromkeys(outside) if p.is_file()]
        run_record = f"git:{commit}" if args.run_record == "git" else args.run_record
        reproduce = {"schema": "jwst-asset-reproduce-v1", "repository": "jwst-inspect/jwst_inspect", "commit": commit, "entry_point": args.reproduce_entry,
                     "environment": args.environment, "run_record": run_record, "inputs": inputs, "note": args.status}
        (args.out / "REPRODUCE.json").write_text(json.dumps(reproduce, indent=1) + "\n", encoding="utf-8")
        print(f"[BUNDLE reproduce] commit={commit[:12]} inputs={len(inputs)} run_record={run_record}", flush=True)
    findings = private_findings(args.out)
    if findings:
        raise SystemExit(f"the staged bundle names {len(findings)} private folders or retired aliases; drop or replace those files: " + "; ".join(findings[:20]))
    print(f"[BUNDLE done] files={len(files)} added={len(added)} new={sum(r.get('new', False) for r in added)} provenance={args.out / 'provenance.json'} elapsed_s={time.time() - started:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
