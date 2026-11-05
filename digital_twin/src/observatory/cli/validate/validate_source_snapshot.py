"""Verify immutable native source copies and rejection of concurrent authoring mutations."""

import argparse
import json
import shutil
import uuid
from pathlib import Path
from unittest.mock import patch

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, sha256
from observatory.readiness import snapshot_source, source_identity


def validate_snapshot(args):
    directory = args.attempt / "outputs/validation/source_snapshot" / uuid.uuid4().hex
    source = directory / "authoring/study"
    extension = directory / "authoring/ext"
    source.mkdir(parents=True)
    extension.mkdir()
    shutil.copy2(study / "src/observatory/common.py", source / "common.py")
    shutil.copy2(study / "environment/observatory-validation.requirements.lock", source / "requirements-validation.lock.txt")
    (extension / "extension.toml").write_text("[core]\nreloadable=false\n")
    copied_study, copied_extension, identity = snapshot_source(source, extension, directory / "native")
    original = sha256(copied_study / "common.py")
    (source / "common.py").write_text((source / "common.py").read_text() + "\n# Source isolation validation mutation.\n")
    assert sha256(copied_study / "common.py") == original and identity != source_identity(source, extension)
    before = source_identity(source, extension)
    (source / "requirements-validation.lock.txt").write_text(
        (source / "requirements-validation.lock.txt").read_text() + "\n# Dependency identity validation.\n"
    )
    assert before != source_identity(source, extension)
    copytree = shutil.copytree

    def mutate_after_copy(src, dst, **kwargs):
        value = copytree(src, dst, **kwargs)
        if Path(src) == source:
            (source / "common.py").write_text((source / "common.py").read_text() + "\n# Concurrent-copy validation mutation.\n")
        return value

    with patch("observatory.readiness.shutil.copytree", side_effect=mutate_after_copy):
        try:
            snapshot_source(source, extension, directory / "concurrent")
        except RuntimeError as exc:
            failure = str(exc)
        else:
            raise AssertionError("concurrent source edit was accepted")
    atomic_json(
        directory / "result.json",
        {
            "status": "passed",
            "identity": identity,
            "checks": [
                "copied source bytes survive later authoring edits",
                "dependency lock changes affect source identity",
                "concurrent authoring edits reject the session snapshot",
            ],
            "rejected_concurrent_copy": failure,
        },
    )
    print(f"Source snapshot validation passed path={directory / 'result.json'}", flush=True)


def export_inventory(attempt, output, extras, baseline=None):
    import collections
    import csv
    import hashlib
    import os
    import stat
    import subprocess
    import time

    from observatory.common import knob, utc

    repo = study.parents[3]
    extension = repo / "digital_twin/src/exts/dt.solar.observatory"
    attempt = Path(os.path.abspath(attempt))
    output = Path(os.path.abspath(output))
    output.mkdir(parents=True, exist_ok=True)
    roots = list(dict.fromkeys(Path(os.path.abspath(path)) for path in (study, extension, attempt, *extras)))
    root_set = set(roots)
    started = utc()
    errors = []
    entries = {}
    edges = []
    manifests = {}
    source_paths = set()
    tracked = set(os.fsdecode(subprocess.check_output(["git", "ls-files", "-z"], cwd=repo)).split("\0"))
    status = iter(os.fsdecode(subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=all", "-z"], cwd=repo)).split("\0"))
    statuses = {}
    for line in status:
        if not line:
            continue
        statuses[line[3:]] = line[:2]
        if "R" in line[:2] or "C" in line[:2]:
            next(status, None)

    def visit(path, root):
        path = Path(os.path.abspath(path))
        if path in entries:
            return
        row = {"path": str(path), "parent": str(path.parent), "root": str(root), "observed_utc": utc()}
        try:
            value = path.lstat()
            kind = (
                "symlink"
                if stat.S_ISLNK(value.st_mode)
                else "directory"
                if stat.S_ISDIR(value.st_mode)
                else "file"
                if stat.S_ISREG(value.st_mode)
                else "special"
            )
            row.update(type=kind, size=value.st_size, mtime_ns=value.st_mtime_ns, device=value.st_dev, inode=value.st_ino)
            if kind == "symlink":
                row.update(symlink_target=os.readlink(path))
                try:
                    row.update(resolved_target=str(path.resolve()), target_exists=path.exists())
                except (OSError, RuntimeError) as exc:
                    row.update(target_exists=None, error=f"{type(exc).__name__}: {exc}")
                    errors.append(row.copy())
        except OSError as exc:
            row.update(type="missing" if isinstance(exc, FileNotFoundError) else "unreadable", size=None, error=f"{type(exc).__name__}: {exc}")
            errors.append(row.copy())
        entries[path] = row

    for root in roots:
        root = Path(os.path.abspath(root))
        visit(root, root)
        if root.is_dir() and not root.is_symlink():
            for base, dirs, files in os.walk(root, followlinks=False, onerror=lambda exc: errors.append({"path": exc.filename, "error": str(exc)})):
                for name in [*dirs, *files]:
                    visit(Path(base) / name, root)
        print(f"Inventory enumerated root={root} entries={len(entries)}", flush=True)
    baseline_record = None
    if baseline is not None:
        baseline = Path(baseline).resolve()
        unchanged = []
        prior_count = 0
        with baseline.open() as previous:
            for line in previous:
                prior = json.loads(line)
                path = Path(prior["path"])
                prior_count += 1
                if path not in entries:
                    visit(path, path)
                current = entries[path]
                signature = ("type", "size", "mtime_ns", "device", "inode", "symlink_target")
                if all(current.get(key) == prior.get(key) for key in signature) and current["type"] not in ("missing", "unreadable"):
                    unchanged.append(path)
        for path in unchanged:
            entries.pop(path)
        baseline_record = {
            "path": str(baseline),
            "sha256": sha256(baseline),
            "prior_entries": prior_count,
            "unchanged_entries": len(unchanged),
            "merge_rule": "Replace baseline entries by matching absolute path; retain all other baseline entries. New references and changed/missing entries are included; classifications do not establish acceptance.",
        }
        print(f"Inventory delta baseline={baseline} unchanged={len(unchanged)} inspect={len(entries)}", flush=True)

    def references(value, origin, pointer=""):
        if isinstance(value, dict):
            status_value = value.get("status")
            if isinstance(status_value, str) and not pointer:
                manifests[origin]["reported_status"] = status_value
            for key, item in value.items():
                references(item, origin, pointer + "/" + str(key).replace("~", "~0").replace("/", "~1"))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                references(item, origin, pointer + "/" + str(index))
        elif (
            isinstance(value, str)
            and value.startswith(("/home/", "/data/", "/tmp/", "https://", "http://"))
            and "\n" not in value
            and len(value) < knob("OBS_INVENTORY_PATH_CHARS", 4096)
        ):
            edges.append({"from": str(origin), "to": value, "json_pointer": pointer, "kind": "declared_reference"})
            if value.startswith(("/home/", "/data/", "/tmp/")) and not any(x in value.lower() for x in (".netrc", "credential", "token", "cookie", "secret")):
                source_paths.add(Path(value))

    json_limit = knob("OBS_INVENTORY_MANIFEST_BYTES", 16777216)
    for path, row in list(entries.items()):
        if row["type"] != "file" or path.suffix != ".json" or row["size"] > json_limit:
            continue
        if not (
            any(word in path.name for word in ("manifest", "result", "selection", "config", "identity", "receipt", "current", "source", "inputs"))
            or path.parent == study / "config/observatory"
        ):
            continue
        try:
            content = path.read_bytes()
            value = json.loads(content)
            manifests[path] = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}
            references(value, path)
        except (OSError, ValueError) as exc:
            errors.append({"path": str(path), "error": str(exc), "phase": "read_manifest"})
    for path in sorted(source_paths):
        if path not in entries:
            visit(path, path)
    incoming = collections.defaultdict(list)
    outgoing = collections.defaultdict(list)
    for edge in edges:
        incoming[edge["to"]].append({"path": edge["from"], "json_pointer": edge["json_pointer"]})
        outgoing[edge["from"]].append(edge["to"])
    manifests_by_parent = collections.defaultdict(list)
    for path, value in manifests.items():
        manifests_by_parent[path.parent].append(value)
    requirements = [
        ("ocean", ["OBS-07"]),
        ("terrain", ["OBS-07", "OBS-08"]),
        ("sky", ["OBS-09"]),
        ("solar", ["OBS-08"]),
        ("sun", ["OBS-08"]),
        ("veritas", ["OBS-19", "OBS-20"]),
        ("encounter", ["OBS-19"]),
        ("roman", ["OBS-06", "OBS-20"]),
        ("record", ["OBS-15", "OBS-21"]),
        ("capture", ["OBS-15", "OBS-21"]),
        ("launch", ["OBS-01", "OBS-06"]),
        ("mcp", ["OBS-02"]),
        ("director", ["OBS-10", "OBS-12"]),
        ("overlay", ["OBS-11"]),
        ("orbit", ["OBS-04", "OBS-11"]),
        ("physics", ["OBS-04"]),
        ("mission", ["OBS-06", "OBS-20"]),
        ("tour", ["OBS-13"]),
        ("camera", ["OBS-10"]),
        ("performance", ["OBS-17"]),
    ]
    counts = collections.Counter()
    bytes_total = 0
    last = time.monotonic()
    full_limit = knob("OBS_INVENTORY_FULL_HASH_BYTES", 1048576)
    prefix_limit = knob("OBS_INVENTORY_PREFIX_HASH_BYTES", 65536)
    if full_limit < 0 or prefix_limit <= 0:
        raise ValueError("inventory full-hash boundary must be nonnegative and prefix length positive")
    names = [
        "path",
        "type",
        "purpose",
        "category",
        "parent",
        "size",
        "classification",
        "git_status",
        "sha256",
        "hash_scope",
        "inspected_bytes",
        "manifest_references",
        "dependencies",
        "requirements",
        "disposition",
        "disposition_basis",
        "symlink_target",
        "resolved_target",
        "error",
    ]
    temporary = output / "files.partial.jsonl"
    csv_temp = output / "files.partial.csv"
    with temporary.open("w") as stream, csv_temp.open("w") as table:
        writer = csv.DictWriter(table, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        for index, (path, row) in enumerate(sorted(entries.items())):
            try:
                relative = str(path.relative_to(repo))
                in_repo = True
            except ValueError:
                relative = ""
                in_repo = False
            row["git_status"] = statuses.get(relative, "tracked_clean" if relative in tracked else "untracked") if in_repo else "outside_repository"
            try:
                parts = path.relative_to(attempt).parts
                category = parts[0] if parts else "attempt"
                classification = "generated_or_acquired"
            except ValueError:
                category = "source" if in_repo else "external_dependency"
                classification = "source" if in_repo else "external_input"
            row.update(category=category, classification=classification, purpose=category.replace("_", " ") + " / " + path.name)
            if "__pycache__" in path.parts:
                row.update(category="python_cache", purpose="Generated Python bytecode cache")
            local_text = "/".join(
                path.parts[len(study.parts) :]
                if path.is_relative_to(study)
                else path.parts[len(attempt.parts) :]
                if path.is_relative_to(attempt)
                else path.parts[-3:]
            ).lower()
            row["requirements"] = sorted({req for word, reqs in requirements if word in local_text for req in reqs}) or ["OBS-00"]
            row["requirements_basis"] = "Path classification; requirement record is the acceptance authority"
            refs = incoming.get(str(path), [])
            parent = path.parent
            nearest = []
            while not nearest and parent != parent.parent:
                nearest = manifests_by_parent.get(parent, [])
                if parent in root_set:
                    break
                parent = parent.parent
            row["manifest_references"] = refs or nearest
            row["dependencies"] = outgoing.get(str(path), [])
            statuses_found = [ref.get("reported_status", "") for ref in nearest]
            row["disposition"] = (
                "failed"
                if any("fail" in x.lower() for x in statuses_found)
                else "experimental"
                if category in ("outputs", "checkpoints", "runtime", "logs", "jobs")
                else "current"
            )
            row["disposition_basis"] = (
                "Nearest retained manifest status: " + repr(statuses_found) if statuses_found else "Location classification only; no acceptance inferred"
            )
            if row["type"] == "file":
                boundary = row["size"]
                limit = boundary if boundary <= full_limit or in_repo else min(boundary, prefix_limit)
                try:
                    digest = hashlib.sha256()
                    with path.open("rb") as data:
                        remaining = limit
                        while remaining:
                            chunk = data.read(min(remaining, knob("OBS_HASH_BLOCK_BYTES", 1048576)))
                            if not chunk:
                                break
                            digest.update(chunk)
                            remaining -= len(chunk)
                    row.update(
                        sha256=digest.hexdigest(),
                        hash_scope="incomplete_read_not_full_integrity"
                        if remaining
                        else "complete_at_boundary"
                        if limit == boundary
                        else "prefix_only_not_full_integrity",
                        inspected_bytes=limit - remaining,
                        observed_byte_boundary=boundary,
                    )
                    current = path.stat()
                    row["changed_during_inspection"] = (
                        remaining != 0
                        or current.st_size != boundary
                        or current.st_mtime_ns != row["mtime_ns"]
                        or current.st_dev != row["device"]
                        or current.st_ino != row["inode"]
                    )
                    if path in manifests:
                        row["manifest_content_sha256"] = manifests[path]["sha256"]
                    if path.suffix == ".py" and in_repo:
                        import ast

                        try:
                            row["purpose"] = ast.get_docstring(ast.parse(path.read_text())) or row["purpose"]
                        except (SyntaxError, UnicodeError):
                            pass
                except OSError as exc:
                    row["error"] = str(exc)
                    errors.append({"path": str(path), "error": str(exc), "phase": "hash"})
                bytes_total += boundary
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
            counts[row["type"]] += 1
            if time.monotonic() - last > knob("OBS_INVENTORY_PROGRESS_S", 15.0):
                print(f"Inventory recorded entries={index + 1}/{len(entries)} path={path}", flush=True)
                last = time.monotonic()
    temporary.replace(output / "files.jsonl")
    csv_temp.replace(output / "files.csv")
    atomic_json(
        output / "dependencies.json",
        {
            "schema": "observatory-dependencies-v1",
            "edges": edges,
            "qualification": "Declared JSON references, not a claim of transitive runtime dependency completeness; source-preserving USD adapters retain exact asset manifests.",
        },
    )
    atomic_json(
        output / "inventory_summary.json",
        {
            "schema": "observatory-inventory-v1",
            "started_at": started,
            "ended_at": utc(),
            "baseline": baseline_record,
            "roots": [str(p) for p in roots],
            "counts": dict(counts),
            "total_recorded_file_bytes": bytes_total,
            "errors": errors,
            "files": {"jsonl": str(output / "files.jsonl"), "csv": str(output / "files.csv")},
            "hash_policy": {
                "full_file_max_bytes": full_limit,
                "prefix_bytes_for_larger_files": prefix_limit,
                "source_files": "Full content hashes",
                "growing_logs": "Record byte boundary, inspected bytes, prefix hash and changed-during-read flag",
                "qualification": "A prefix hash is not a full content-integrity verdict; consult each manifest reference for complete retained hashes.",
            },
            "disposition_policy": "Conservative path/nearest-manifest classification, not native acceptance; final handoff and requirement map override historical manifests.",
            "self_inventory": "Snapshot includes pre-existing output entries at enumeration; generated inventory streams are listed in inventory_artifacts.json afterward.",
        },
    )
    atomic_json(
        output / "inventory_artifacts.json",
        {
            "files": [
                {"path": str(output / name), "bytes": (output / name).stat().st_size, "sha256": sha256(output / name)}
                for name in ("files.jsonl", "files.csv", "dependencies.json", "inventory_summary.json")
            ]
        },
    )
    print(f"Inventory complete output={output} counts={dict(counts)} errors={len(errors)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--inventory-output", type=Path)
    parser.add_argument("--inventory-baseline", type=Path, help="Emit changed, new and missing entries relative to an immutable prior JSONL inventory")
    parser.add_argument("--inventory-extra", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.inventory_output:
        export_inventory(args.attempt, args.inventory_output, args.inventory_extra, args.inventory_baseline)
    else:
        validate_snapshot(args)


if __name__ == "__main__":
    main()
