"""Seal retained attempt subtrees, retained folders, or a finalized publication, under records/runs/<study>: a verified copy that names no private folder, read-only under root custody.

attempt: copy the named subtrees of an attempt, rewrite the attempt root and the named package clones to the record's own paths, turn any other private folder name into an account-neutral token, verify and seal.
directory: the same for a retained folder that is not an attempt, sealed under snapshots_<date>/<name>.
package: copy a finalized publication verbatim, verify its manifest, refuse any private folder path, and seal it beside the attempt's record.
repair-links: repoint a sealed record's symlinks that still name its private source at the record's own sealed copy, recorded in seal.json.

A symlink is sealed only as a relative link to a path the same seal copies, or as a link into a published shared tree; any other link refuses the seal.
"""

import argparse
import csv
import getpass
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from observatory.common import atomic_json, knob, sha256, utc
from observatory.publication import (
    MARSHAL_SUFFIXES,
    PARQUET_SUFFIXES,
    USD_SUFFIXES,
    is_text,
    path_replacer,
    private_path_findings,
    private_scratch,
    private_scratch2,
    redaction_pairs,
    rewrite_marshalled,
    rewrite_parquet,
    rewrite_text,
    rewrite_usd_layers,
    usd_interpreter,
    verify_publication,
)

RECORDS = Path(knob("DT_RECORDS_RUNS", "/data/groups/digital_twin/records/runs"))
PUBLISHED_PACKAGE = str(knob("OBS_PUBLICATION_PACKAGE_ROOT", "/data/groups/digital_twin"))


def custody_required(records):
    """Records under the group root are root custody; a records root elsewhere (a rehearsal in private scratch) is sealed as the invoking account."""
    return Path(records).resolve().is_relative_to(Path(PUBLISHED_PACKAGE))


def copy_tree(pairs, workers, label):
    """Copy (source, destination) files with a bounded thread pool and a progress line on a cadence."""
    cadence = int(knob("OBS_SEAL_PROGRESS_FILES", 500))
    started = time.perf_counter()
    copied = [0, 0]

    def one(pair):
        source, destination = pair
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination, follow_symlinks=False)
        return destination.stat().st_size if not destination.is_symlink() else 0

    print(f"Seal copy start {label} files={len(pairs)} workers={workers}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for size in pool.map(one, pairs):
            copied[0] += 1
            copied[1] += size
            if copied[0] % cadence == 0:
                print(f"Seal copy {label} {copied[0]}/{len(pairs)} files bytes={copied[1]} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    print(f"Seal copy done {label} files={copied[0]} bytes={copied[1]} elapsed_s={time.perf_counter() - started:.1f}", flush=True)


def manifest_rows(root, paths, source_digests=None):
    rows = []
    for path in paths:
        relative = str(path.relative_to(root))
        if path.is_symlink():
            rows.append({"path": relative, "type": "symlink", "bytes": 0, "sha256": "", "target": str(path.readlink()), "source_sha256": ""})
        else:
            digest = sha256(path)
            rows.append({"path": relative, "type": "file", "bytes": path.stat().st_size, "sha256": digest, "target": "", "source_sha256": (source_digests or {}).get(relative, digest)})
    return rows


def write_manifest(path, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["path", "type", "bytes", "sha256", "target", "source_sha256"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buffer.getvalue())
    return sha256(path)


def apply_custody(directory):
    """Root owns the record, the group reads it, nobody writes it."""
    group = directory.parent.stat().st_gid
    for path in sorted(directory.rglob("*"), reverse=True):
        if path.is_symlink():
            os.lchown(path, 0, group)
            continue
        os.chown(path, 0, group)
        path.chmod(0o2550 if path.is_dir() else 0o440)
    os.chown(directory, 0, group)
    directory.chmod(0o2550)


def shared_roots():
    """Published shared trees a sealed symlink may point into."""
    return tuple(Path(item) for item in str(knob("OBS_PUBLICATION_EXTERNAL_ROOTS", "/data/shared/assets,/data/shared/raw,/data/shared/containers")).split(","))


def relink_copied_symlinks(pairs, source, copy, aliases=()):
    """Point every copied symlink whose target was sealed beside it at that sealed copy by a relative path; return the links moved and the ones no sealed or shared target can serve."""
    moved, unresolved = [], []
    roots = [source, *aliases]
    for origin, destination in pairs:
        if not destination.is_symlink():
            continue
        raw = str(origin.readlink())
        target = Path(os.path.normpath(origin.parent / raw))
        if any(target.is_relative_to(parent) for parent in shared_roots()):
            continue
        root = next((candidate for candidate in roots if target.is_relative_to(candidate)), None)
        mapped = copy / target.relative_to(root) if root is not None else None
        if mapped is None or not mapped.exists():
            unresolved.append((str(destination.relative_to(copy.parent)), raw))
            continue
        relative = os.path.relpath(mapped, destination.parent)
        if raw != relative:
            destination.unlink()
            os.symlink(relative, destination)
            moved.append((str(destination.relative_to(copy.parent)), raw, relative))
    return moved, unresolved


def seal_tree(source, record, subtrees, package_roots, workers, identity, aliases=()):
    """Copy subtrees of source into record/<copy>, relocate them to the record, refuse any private path left, and write manifest.csv and seal.json; aliases are other paths the source was reached by (a scratch link to a cold copy), which its receipts may name."""
    aliases = tuple(Path(alias) for alias in aliases if Path(alias) != source)
    if record.exists():
        raise SystemExit(f"refused: {record} already exists; a superseded record gets a new id, an existing one is never edited")
    started = time.perf_counter()
    copy = record / identity["copy"]
    pairs, excluded = [], 0
    for subtree in subtrees:
        path = (source / subtree).resolve() if subtree != "." else source
        if not path.is_relative_to(source) or not path.exists():
            raise SystemExit(f"refused: subtree {subtree} is missing or leaves {source}")
        files = [path] if path.is_file() else sorted(child for child in path.rglob("*") if child.is_file() or child.is_symlink())
        # bytecode caches are rebuilt by any interpreter and embed the absolute path of the source they were compiled from
        caches = [child for child in files if "__pycache__" in child.parts or child.suffix == ".pyc"]
        excluded += len(caches)
        pairs += [(child, copy / child.relative_to(source)) for child in files if child not in set(caches)]
    source_digests = {str(Path(identity["copy"]) / child.relative_to(source)): sha256(child) for child, _ in pairs if not child.is_symlink()}
    print(f"Seal start source={identity['name']} subtrees={subtrees} files={len(pairs)} record={record}", flush=True)
    record.mkdir(parents=True)
    copy_tree(pairs, workers, identity["name"])
    # a link copied as written would name the private folder it came from, which no member can follow
    relinked, unresolved = relink_copied_symlinks(pairs, source, copy, aliases)
    if unresolved:
        for path, raw in unresolved:
            print(f"Seal refused symlink path={path} target={raw}", flush=True)
        shutil.rmtree(record)
        raise SystemExit(f"refused: {len(unresolved)} symlinks point at nothing this seal copies or a shared tree holds; seal the subtree they name, or copy the files into the attempt; the partial copy at {record} was removed")
    print(f"Seal symlinks relinked={len(relinked)} into the record", flush=True)
    # the sealed copy names its own record and the published package, never the folder it came from or the clone that ran it
    substitutions = [(str(source), str(copy)), *[(str(alias), str(copy)) for alias in aliases], *[(str(Path(root).resolve()), PUBLISHED_PACKAGE) for root in package_roots]]
    relocate, redact = path_replacer(substitutions), path_replacer(redaction_pairs())
    limit = int(knob("OBS_PUBLICATION_TEXT_MAX_BYTES", 1 << 30))
    rewritten = 0
    for _, destination in pairs:
        if not destination.is_symlink() and is_text(destination, limit) and rewrite_text(destination, lambda text: redact(relocate(text))):
            rewritten += 1
    rewrite_marshalled([destination for _, destination in pairs if destination.suffix in MARSHAL_SUFFIXES and not destination.is_symlink()], [*substitutions, *redaction_pairs()])
    tables = rewrite_parquet([destination for _, destination in pairs if destination.suffix in PARQUET_SUFFIXES and not destination.is_symlink()], lambda text: redact(relocate(text)))
    layers = [destination for _, destination in pairs if destination.suffix in USD_SUFFIXES and not destination.is_symlink()]
    usd = rewrite_usd_layers(layers, [*substitutions, *redaction_pairs()], usd_interpreter()) if layers else {}
    findings = private_path_findings(record)["findings"]
    # an executed notebook's PDF prints the paths of its run in compressed text that cannot be rewritten without forging the document; it is listed, never altered
    unrewritable = [row for row in findings if row["kind"] == "pdf_text"]
    refused = [row for row in findings if row["kind"] != "pdf_text"]
    if refused:
        for row in refused:
            print(f"Seal refused path={row['path']} kind={row['kind']} sample={row['sample']}", flush=True)
        # an unsealed copy under the record id would block the id and sit readable by the group; the source attempt holds the same files
        shutil.rmtree(record)
        raise SystemExit(f"refused: sealed copy still names {len(refused)} private paths or credentials in {len({row['path'] for row in refused})} files; the partial copy at {record} was removed")
    rows = manifest_rows(record, sorted(destination for _, destination in pairs), source_digests)
    manifest_sha = write_manifest(record / "manifest.csv", rows)
    seal = {
        **identity["fields"],
        "source": next((f"${{{token}}}/{path.relative_to(folder)}" for path in (source, *aliases) for folder, token in ((private_scratch2(), "DT_PRIVATE_SCRATCH2"), (private_scratch(), "DT_PRIVATE_SCRATCH")) if path.is_relative_to(folder)), identity["name"]),
        "source_aliases": len(aliases),
        "subtrees": subtrees,
        "copy": identity["copy"],
        "files": sum(row["type"] == "file" for row in rows),
        "symlinks": sum(row["type"] == "symlink" for row in rows),
        "symlinks_relinked": len(relinked),
        "bytes": sum(row["bytes"] for row in rows),
        "excluded_bytecode_caches": excluded,
        "manifest_sha256": manifest_sha,
        "relocation": {"targets": [str(copy), PUBLISHED_PACKAGE], "text_files_rewritten": rewritten, "parquet_tables_rewritten": sum(tables.values()), "usd_layers_rewritten": sum(1 for counts in usd.values() if counts["asset_paths"] or counts["strings"]), "tokens": sorted({token for _, token in redaction_pairs()}), "rule": "the source folder and the named package clones became the record's own paths and the published package; any other private folder name became an account-neutral token; source_sha256 in manifest.csv keeps each file's digest before the rewrite"},
        "private_path_findings": 0,
        "unrewritable_provenance": {"kind": "pdf_text", "files": sorted({row["path"] for row in unrewritable}), "samples": len(unrewritable), "rule": "text printed inside an executed notebook's PDF; the PDF is kept as run, and no other file of the record names a private folder"},
        "verified": "every sealed file is hashed into manifest.csv beside its source digest; apart from the listed PDF text, the sealed copy names no local account's home or scratch folder",
        "sealed_utc": utc(),
        "sealed_by": os.environ.get("SUDO_USER") or getpass.getuser(),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    atomic_json(record / "seal.json", seal)
    print(f"Seal done record={record} files={seal['files']} bytes={seal['bytes']} manifest_sha256={manifest_sha[:16]} text_rewritten={rewritten} elapsed_s={seal['elapsed_s']}", flush=True)
    return seal


def seal_attempt(args):
    given = args.attempt.absolute()
    attempt = args.attempt.resolve()
    if not (attempt / "attempt.json").is_file():
        raise SystemExit(f"refused: {attempt} is not an allocated attempt root")
    experiment = json.loads((attempt / "attempt.json").read_text()).get("experiment", attempt.name.split("__")[0])
    identity = {"name": attempt.name, "copy": "attempt", "fields": {"schema": "attempt_seal_v2", "attempt_id": attempt.name, "experiment": experiment, "study": args.study}}
    seal = seal_tree(attempt, args.records / args.study / attempt.name, args.subtree, args.package_root, args.workers, identity, aliases=(given,))
    if custody_required(args.records):
        apply_custody(args.records / args.study / attempt.name)
    return seal


def seal_directory(args):
    """A retained private folder that is not an attempt (a legacy snapshot, a package copy) is sealed under a dated snapshot folder."""
    given = args.directory.absolute()
    source = args.directory.resolve()
    name = args.name or given.name
    record = args.records / args.study / f"snapshots_{args.date}" / name
    identity = {"name": name, "copy": "directory", "fields": {"schema": "directory_seal_v1", "name": name, "study": args.study, "snapshot_date": args.date}}
    seal = seal_tree(source, record, args.subtree or ["."], args.package_root, args.workers, identity, aliases=(given,))
    if custody_required(args.records):
        snapshots = record.parent
        os.chown(snapshots, 0, snapshots.parent.stat().st_gid)
        snapshots.chmod(0o2550)
        apply_custody(record)
    return seal


def seal_package(args):
    package = args.package.resolve()
    manifest = verify_publication(package)
    publication = json.loads((package / "handoff/publication.json").read_text())
    attempt_id = publication["source"].get("attempt_id")
    if not attempt_id or not (package / "handoff/finalization.json").is_file():
        raise SystemExit("refused: only a finalized publication with a named source attempt is sealed")
    findings = private_path_findings(package)["findings"]
    if findings:
        raise SystemExit(f"refused: the publication names {len(findings)} private paths, first {findings[:3]}")
    record = args.records / args.study / attempt_id
    destination = record / args.name
    if destination.exists():
        raise SystemExit(f"refused: {destination} already exists")
    started = time.perf_counter()
    files = sorted(path for path in package.rglob("*") if path.is_file())
    record.mkdir(parents=True, exist_ok=True)
    copy_tree([(path, destination / path.relative_to(package)) for path in files], args.workers, f"{attempt_id}/{args.name}")
    copied = verify_publication(destination)
    if copied["files"] != manifest["files"]:
        raise SystemExit("refused: the sealed copy's manifest differs from the publication's")
    seal = {
        "schema": "publication_seal_v1",
        "attempt_id": attempt_id,
        "study": args.study,
        "package": args.name,
        "publication_root": publication["publication_root"],
        "publication_manifest_sha256": sha256(package / "handoff/manifest.json"),
        "finalization_sha256": sha256(package / "handoff/finalization.json"),
        "files": manifest["count"],
        "bytes": manifest["bytes"],
        "private_path_findings": 0,
        "verified": "every file of the sealed copy matches handoff/manifest.json by size and sha256",
        "sealed_utc": utc(),
        "sealed_by": os.environ.get("SUDO_USER") or getpass.getuser(),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    atomic_json(record / f"{args.name}_seal.json", seal)
    if custody_required(args.records):
        apply_custody(record)
    print(f"Seal package done record={destination} files={seal['files']} bytes={seal['bytes']} manifest_sha256={seal['publication_manifest_sha256'][:16]} elapsed_s={seal['elapsed_s']}", flush=True)
    return seal


def repair_links(args):
    """Repoint a sealed record's symlinks that still name the private folder it was sealed from at the record's own sealed copy, and record the repair in seal.json."""
    record = args.record.resolve()
    seal_path, manifest_path = record / "seal.json", record / "manifest.csv"
    seal = json.loads(seal_path.read_text())
    copy = record / seal["copy"]
    source_name = seal.get("attempt_id") or seal.get("name") or record.name
    changes, unresolved = [], []
    for link in sorted(path for path in record.rglob("*") if path.is_symlink()):
        raw = str(link.readlink())
        target = Path(os.path.normpath(link.parent / raw))
        if target.is_relative_to(record) or any(target.is_relative_to(parent) for parent in shared_roots()):
            continue
        parts = target.parts
        mapped = copy.joinpath(*parts[parts.index(source_name) + 1:]) if source_name in parts else None
        if mapped is None or not mapped.exists() or not mapped.resolve().is_relative_to(record):
            unresolved.append((str(link.relative_to(record)), raw))
            continue
        changes.append((link, raw, os.path.relpath(mapped, link.parent)))
    print(f"Repair links record={record.name} links={len(changes)} unresolved={len(unresolved)}", flush=True)
    if unresolved:
        for path, raw in unresolved:
            print(f"Repair refused path={path} target={raw}", flush=True)
        raise SystemExit(f"refused: {len(unresolved)} symlinks of {record.name} name nothing the record seals; nothing was changed")
    if not changes:
        return seal
    group = record.stat().st_gid
    for link, raw, relative in changes:
        staged = link.with_name(f".{link.name}.relink")
        os.symlink(relative, staged)
        staged.replace(link)
        if custody_required(record.parent.parent):
            os.lchown(link, 0, group)
        print(f"Repair link path={link.relative_to(record)} from={raw} to={relative}", flush=True)
    moved = {str(link.relative_to(record)): relative for link, _, relative in changes}
    rows = list(csv.DictReader(io.StringIO(manifest_path.read_text())))
    for row in rows:
        if row["path"] in moved:
            row["target"] = moved[row["path"]]
    before = seal["manifest_sha256"]
    seal["manifest_sha256"] = write_manifest(manifest_path, rows)
    seal.setdefault("repairs", []).append({
        "kind": "symlink_relocation",
        "repaired_utc": utc(),
        "repaired_by": os.environ.get("SUDO_USER") or getpass.getuser(),
        "links": [{"path": str(link.relative_to(record)), "from": raw, "to": relative} for link, raw, relative in changes],
        "manifest_sha256_before": before,
        "rule": "a link sealed as written named the private folder the record came from; it now points at the record's own sealed copy of the same path, and no file bytes changed",
    })
    atomic_json(seal_path, seal)
    if custody_required(record.parent.parent):
        for path in (seal_path, manifest_path):
            os.chown(path, 0, group)
            path.chmod(0o440)
    print(f"Repair done record={record.name} links={len(changes)} manifest_sha256={seal['manifest_sha256'][:16]} before={before[:16]}", flush=True)
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    attempt = sub.add_parser("attempt", help="seal named subtrees of an attempt")
    attempt.add_argument("--attempt", required=True, type=Path)
    attempt.add_argument("--subtree", action="append", required=True, help="attempt-relative file or directory; repeat for several")
    attempt.add_argument("--package-root", action="append", default=[], help="package clone the attempt's receipts name; rewritten to the published package")
    directory = sub.add_parser("directory", help="seal a retained private folder that is not an attempt under snapshots_<date>")
    directory.add_argument("--directory", required=True, type=Path)
    directory.add_argument("--name")
    directory.add_argument("--date", default=time.strftime("%Y%m%d", time.gmtime()), help="snapshot folder date, UTC")
    directory.add_argument("--subtree", action="append", help="directory-relative subtree; the whole folder by default")
    directory.add_argument("--package-root", action="append", default=[])
    package = sub.add_parser("package", help="seal a finalized publication beside its attempt's record")
    package.add_argument("--package", required=True, type=Path)
    package.add_argument("--name", default="package")
    for child in (attempt, directory, package):
        child.add_argument("--study", required=True)
        child.add_argument("--records", type=Path, default=RECORDS)
        child.add_argument("--workers", type=int, default=int(knob("OBS_SEAL_WORKERS", 8)))
    repair = sub.add_parser("repair-links", help="repoint a sealed record's symlinks that name its private source at the record's own copy")
    repair.add_argument("--record", required=True, type=Path)
    args = parser.parse_args()
    records = args.record.resolve().parent.parent if args.mode == "repair-links" else args.records
    if custody_required(records) and os.geteuid() != 0:
        raise SystemExit(f"refused: sealing under {records} is root custody; run through sudo")
    {"attempt": seal_attempt, "directory": seal_directory, "package": seal_package, "repair-links": repair_links}[args.mode](args)


if __name__ == "__main__":
    main()
