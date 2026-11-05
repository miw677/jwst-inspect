"""Deliver the full hash-pinned v2 candidate; no quality or split promotion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


CLONE_FALLBACK_ERRNOS = {18, 22, 38, 95}  # EXDEV, EINVAL, ENOSYS, EOPNOTSUPP


def clone_or_copy(source, target):
    """Copy one file by copy_file_range, which shares blocks on a block-cloning filesystem, else by bytes; returns the method used."""
    with source.open("rb") as src, target.open("xb") as dst:
        remaining = os.fstat(src.fileno()).st_size
        try:
            while remaining > 0:
                done = os.copy_file_range(src.fileno(), dst.fileno(), remaining)
                if done == 0:
                    break
                remaining -= done
            if remaining == 0:
                return "copy_file_range"
        except OSError as error:
            if error.errno not in CLONE_FALLBACK_ERRNOS:
                raise
        src.seek(0)
        dst.seek(0)
        dst.truncate()
        shutil.copyfileobj(src, dst, 1024 * 1024)
        return "bytes"


def evidence_inventory(spec):
    source, destination = Path(spec["source"]), Path(spec["destination"])
    if destination.parent != Path("/data/shared/datasets"):
        raise ValueError("Evidence destination must be directly under shared datasets")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    manifest = source / spec["manifest"]
    if manifest.is_symlink() or digest(manifest) != spec["manifest_sha256"]:
        raise ValueError("Evidence manifest changed")
    rows, seen, size = [], set(), 0
    for row in json.loads(manifest.read_text())["files"]:
        name, expected = row["relative_path"], row["sha256"]
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in seen:
            raise ValueError(f"Unsafe/duplicate evidence path: {name}")
        path = source / relative
        if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()) or not path.is_file():
            raise ValueError(f"Invalid evidence source: {name}")
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("Invalid evidence SHA256")
        if path.stat().st_size != row["bytes"]:
            raise ValueError(f"Evidence size changed: {name}")
        seen.add(name)
        size += row["bytes"]
        rows.append((name, expected))
    if len(rows) != spec["files"] or size != spec["bytes"]:
        raise ValueError("Evidence inventory count/size changed")
    rows.append((spec["manifest"], spec["manifest_sha256"]))
    sidecar = source / "COPY_MANIFEST.sha256"
    if sidecar.is_symlink() or sidecar.read_text().split()[0] != spec["manifest_sha256"]:
        raise ValueError("Evidence checksum sidecar disagrees")
    rows.append((sidecar.name, digest(sidecar)))
    actual = {str(f.relative_to(source)) for f in source.rglob("*") if f.is_file() or f.is_symlink()}
    if actual != {name for name, _ in rows}:
        raise ValueError("Evidence tree differs from manifest plus checksum files")
    return source, destination, rows


def seal(stage):
    for path in stage.rglob("*"):
        path.chmod(0o555 if path.is_dir() else 0o444)
    stage.chmod(0o555)


def expose(stage, destination):
    # Linux atomic rename with no replacement even if the destination races us.
    import ctypes
    import errno
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(stage), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError(f"Destination exists; staging retained: {stage}")
        raise OSError(code, os.strerror(code), str(destination))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--copy", action="store_true")
    args = p.parse_args()
    spec = json.loads(args.spec.read_text())
    src, dest = Path(spec["source"]), Path(spec["destination"])
    if dest.parent != Path("/data/shared/datasets"):
        raise ValueError("Destination must be directly under shared datasets")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    for name, expected in spec["pins"].items():
        if digest(src / name) != expected:
            raise ValueError(f"Changed pinned input: {name}")
    rows, seen, size = [], set(), 0
    for line in (src / "copy_verification/SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        name = name.removeprefix("*")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in seen:
            raise ValueError(f"Unsafe/duplicate name: {name}")
        source = src / relative
        if source.is_symlink() or not source.resolve().is_relative_to(src.resolve()) or not source.is_file():
            raise ValueError(f"Invalid source: {name}")
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("Invalid SHA256")
        seen.add(name)
        size += source.stat().st_size
        rows.append((name, expected))
    if len(rows) != spec["files"] or size != spec["bytes"]:
        raise ValueError("Inventory count/size changed")
    evidence_src, evidence_dest, evidence_rows = evidence_inventory(spec["evidence"])
    if evidence_dest == dest:
        raise ValueError("Destinations must differ")
    print(json.dumps({"evidence_files": spec["evidence"]["files"],
                      "evidence_bytes": spec["evidence"]["bytes"],
                      "evidence_destination": str(evidence_dest),
                      "files":len(rows), "bytes":size, "destination":str(dest),
                      "source_data_rehashed":False, "copy_requested":args.copy}), flush=True)
    if not args.copy:
        return
    if shutil.disk_usage(dest.parent).free < size + spec["evidence"]["bytes"]:
        raise OSError("Insufficient free space")
    stage = Path(tempfile.mkdtemp(prefix=f".{dest.name}.incoming-", dir=dest.parent))
    print(f"Staging: {stage}", flush=True)
    methods = {"copy_file_range": 0, "bytes": 0}
    for i, (name, expected) in enumerate(rows, 1):
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        methods[clone_or_copy(src / name, target)] += 1
        if digest(target) != expected:
            raise ValueError(f"Copied hash mismatch: {name}")
        if i % 4000 == 0:
            print(f"Verified {i}/{len(rows)} methods={methods}", flush=True)
    for name, expected in spec["pins"].items():
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(src / name, target)
        if digest(target) != expected:
            raise ValueError(f"Metadata mismatch: {name}")
    evidence_stage = Path(tempfile.mkdtemp(prefix=f".{evidence_dest.name}.incoming-", dir=evidence_dest.parent))
    print(f"Evidence staging: {evidence_stage}", flush=True)
    evidence_methods = {"copy_file_range": 0, "bytes": 0}
    for name, expected in evidence_rows:
        target = evidence_stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        evidence_methods[clone_or_copy(evidence_src / name, target)] += 1
        if digest(target) != expected:
            raise ValueError(f"Copied evidence hash mismatch: {name}")
    evidence_receipt = dict(spec["evidence"], destination_hashes_verified=len(evidence_rows),
                            copy_methods=evidence_methods,
                            formal_records_intake="pending", original_source_deleted=False)
    (evidence_stage / "COPY_RECEIPT.json").write_text(json.dumps(evidence_receipt, indent=2)+"\n")
    dossier = args.spec.parent
    for name in ("shared_copy.json", "data_card.md", "consumer_profile.json"):
        shutil.copyfile(dossier / name, stage / name)
    receipt = dict(spec, destination_hashes_verified=len(rows),
                   copy_methods=methods,
                   copy_method_note="copy_file_range shares blocks with the source on a block-cloning filesystem; every copied file is SHA256-verified either way",
                   scope="Complete development candidate copy; original failures preserved; no accepted split/model bundled",
                   source_spec_sha256=digest(args.spec),
                   path_mapping={str(src):str(dest), str(evidence_src):str(evidence_dest)}, original_source_deleted=False)
    (stage / "COPY_RECEIPT.json").write_text(json.dumps(receipt, indent=2)+"\n")
    metadata = {str(f.relative_to(stage)):digest(f) for f in stage.rglob("*")
                if f.is_file() and f.relative_to(stage).parts[0] != "dataset"}
    (stage / "metadata_hashes.json").write_text(json.dumps(metadata, indent=2)+"\n")
    seal(stage)
    seal(evidence_stage)
    # Both trees verified before exposure; two renames are not atomic together.
    expose(evidence_stage, evidence_dest)
    print(f"Verified evidence available: {evidence_dest}", flush=True)
    try:
        expose(stage, dest)
    except Exception:
        print(f"Dataset exposure failed; evidence at {evidence_dest}; staging at {stage}", flush=True)
        raise
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
