#!/usr/bin/env python3
"""Reseal a published version after an in-place amendment (D-apmc5-281): rehash what changed, rewrite every manifest and pin that records it, and bring hydrated attempts up to the amended payload.

Run as root, so the root-owned custody files can be rewritten:

  sudo /usr/bin/python3 tools/observatory/reseal_publication.py <versions/<version>> --note "<what changed>" [--repin-targets] [--refresh-attempts] [--lock]

A version that carries an observatory handoff (handoff/manifest.json and handoff/publication.json) has its handoff manifest, external and source dependency digests resealed too, and with --refresh-attempts every attempt hydrated from it links or relocates the new payload and records the new manifest digest, so the launcher keeps reusing it. Unchanged files are not rehashed: a stat cache under RESEAL_CACHE_ROOT keys every digest on size, mtime, ctime and inode, and the first reseal of a version trusts its PUBLICATION_MANIFEST.csv only for files older than its publication.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

CUSTODY = ("PUBLICATION.json", "PUBLICATION_MANIFEST.csv")
USD = (".usd", ".usda", ".usdc")


def knob(name, default):
    raw = os.environ.get(name)
    return type(default)(raw) if raw not in (None, "") else default


CACHE_ROOT = Path(knob("RESEAL_CACHE_ROOT", "/data/shared/ov-cache/digital-twin-demo/reseal"))
SESSIONS_ROOT = Path(knob("RESEAL_SESSIONS_ROOT", "/data/shared/ov-cache/observatory-sessions"))
BLOCK = knob("RESEAL_HASH_BLOCK_BYTES", 1 << 22)
PROGRESS = knob("RESEAL_PROGRESS_FILES", 2000)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def identity(path):
    s = os.stat(path)
    return [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]


def atomic_write(path, text):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as handle:
        handle.write(text)
    mode = path.stat().st_mode & 0o7777 if path.exists() else 0o444
    os.chmod(tmp, mode | 0o200)
    os.replace(tmp, path)
    os.chmod(path, mode)


def atomic_json(path, data):
    atomic_write(path, json.dumps(data, indent=1) + "\n")


class StatCache:
    """Digests keyed by path and stat identity; a file whose identity changed is hashed again."""

    def __init__(self, path):
        self.path = path
        self.rows = json.loads(path.read_text()) if path.is_file() else {}
        self.hashed = 0

    def get(self, path, trusted=None):
        key = str(path)
        ident = identity(path)
        row = self.rows.get(key)
        if row and row["identity"] == ident:
            return row["sha256"]
        value = trusted if trusted is not None else digest(path)
        if trusted is None:
            self.hashed += 1
        self.rows[key] = {"identity": ident, "sha256": value}
        return value

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.rows))
        os.replace(tmp, self.path)


def inventory(version):
    """Every regular file under the version except the custody files; a symlink is refused, as the layout rules require."""
    files, links = [], []
    for directory, dirs, names in os.walk(version):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in names:
            path = Path(directory) / name
            rel = str(path.relative_to(version))
            if path.is_symlink():
                links.append(rel)
            elif path.is_file() and rel not in CUSTODY and not name.endswith(".pyc"):
                files.append(rel)
    if links:
        raise SystemExit(f"symlinks inside {version}: {links[:5]}; a version carries no symlinks")
    return sorted(files)


def published_before(version):
    record = json.loads((version / "PUBLICATION.json").read_text())
    stamp = record.get("published_utc") or record.get("adopted_utc")
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() * 1e9 if stamp else 0


def hash_version(version, cache):
    old = {}
    manifest = version / "PUBLICATION_MANIFEST.csv"
    if manifest.is_file():
        with manifest.open(newline="") as handle:
            old = {row["path"]: row for row in csv.DictReader(handle)}
    cutoff = published_before(version)
    rows = []
    files = inventory(version)
    for index, rel in enumerate(files, 1):
        path = version / rel
        s = path.stat()
        prior = old.get(rel)
        # a file older than the publication with its recorded size is the published file; anything newer is hashed
        trusted = prior["sha256"] if prior and int(prior["bytes"]) == s.st_size and s.st_mtime_ns < cutoff and str(path) not in cache.rows else None
        rows.append({"path": rel, "bytes": s.st_size, "sha256": cache.get(path, trusted)})
        if index % PROGRESS == 0 or index == len(files):
            print(f"[reseal] hashed {index}/{len(files)} files of {version.name}, rehashed {cache.hashed}", flush=True)
    changed = sorted(r["path"] for r in rows if r["path"] in old and old[r["path"]]["sha256"] != r["sha256"])
    added = sorted(r["path"] for r in rows if r["path"] not in old)
    removed = sorted(set(old) - {r["path"] for r in rows})
    return rows, {"changed": changed, "added": added, "removed": removed}


def repin_targets(package, cache):
    """The reconstructed-target pins follow the amended JWST and Roman layers byte for byte."""
    path = package / "config/observatory/reconstructed_targets.json"
    data = json.loads(path.read_text())
    moved = 0
    for target in data["targets"]:
        for item in [target["source"], *target.get("layers", []), *target.get("dependencies", [])]:
            if not isinstance(item, dict) or "path" not in item:
                continue
            p = Path(item["path"])
            if not p.is_file():
                raise SystemExit(f"pinned target file missing: {p}")
            sha, size = cache.get(p), p.stat().st_size
            if item.get("sha256") != sha or item.get("bytes") != size:
                item["sha256"], item["bytes"] = sha, size
                moved += 1
    if moved:
        path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"[reseal] reconstructed target pins updated={moved} file={path}", flush=True)
    return moved


def reseal_handoff(version, package, cache, rows_by_path):
    handoff = version / "handoff"
    publication = json.loads((handoff / "publication.json").read_text())
    cutoff = published_before(version)
    stale_external = []
    for path in list(publication["external_dependencies"]):
        p = Path(path)
        if not p.is_file():
            raise SystemExit(f"external dependency missing: {path}")
        # a shared input older than the publication is the file hydration verified against this digest; a newer one is hashed
        recorded = publication["external_dependencies"][path]
        value = cache.get(p, recorded if p.stat().st_mtime_ns < cutoff and str(p) not in cache.rows else None)
        if value != publication["external_dependencies"][path]:
            stale_external.append(path)
            publication["external_dependencies"][path] = value
    moved_source = []
    for rel in list(publication.get("source_dependencies", {})):
        value = cache.get(package / rel)
        if value != publication["source_dependencies"][rel]:
            moved_source.append(rel)
            publication["source_dependencies"][rel] = value
    publication["payload_files"] = sum(1 for rel in rows_by_path if rel.startswith("attempt/"))
    publication.setdefault("amendments", []).append({"utc": utc(), "external_dependencies_moved": len(stale_external), "source_dependencies_moved": moved_source})
    atomic_json(handoff / "publication.json", publication)
    rows_by_path["handoff/publication.json"] = {"path": "handoff/publication.json", "bytes": (handoff / "publication.json").stat().st_size, "sha256": digest(handoff / "publication.json")}
    files = {rel: {"sha256": row["sha256"], "bytes": row["bytes"]} for rel, row in sorted(rows_by_path.items()) if rel != "handoff/manifest.json"}
    manifest = {"schema": "observatory-publication-manifest-v1", "utc": utc(), "files": files, "count": len(files), "bytes": sum(item["bytes"] for item in files.values())}
    atomic_json(handoff / "manifest.json", manifest)
    rows_by_path["handoff/manifest.json"] = {"path": "handoff/manifest.json", "bytes": (handoff / "manifest.json").stat().st_size, "sha256": digest(handoff / "manifest.json")}
    print(f"[reseal] handoff manifest files={manifest['count']} external moved={len(stale_external)} source moved={moved_source}", flush=True)
    return manifest, digest(handoff / "manifest.json")


def refresh_attempts(version, manifest, manifest_sha, delta, previous_manifest):
    """Bring every attempt hydrated from this version to the amended payload: link new raw and non-relocated outputs, relocate new or changed JSON and USD copies, record the new digest."""
    sys.path.insert(0, str(version / "package/src"))
    from observatory.publication import linked_in_place, path_replacer, rebind_hydrated_hashes, rewrite_text, rewrite_usd_layers  # noqa: E402

    payload = version / "attempt"
    refreshed = []
    for hydration in sorted(SESSIONS_ROOT.glob("*/native_observatory_v1__*/hydration.json")):
        receipt = json.loads(hydration.read_text())
        if Path(receipt.get("publication_root", "")).resolve() != version.resolve():
            continue
        attempt = hydration.parent
        link_payload = bool(receipt.get("linked_payload"))
        replace = path_replacer([tuple(pair) for pair in receipt["substitutions"]])
        linked, copied, usd = [], [], []
        for rel, item in manifest["files"].items():
            if not rel.startswith("attempt/"):
                continue
            relative = Path(rel).relative_to("attempt")
            destination = attempt / relative
            was = previous_manifest.get(rel)
            if was and was["sha256"] == item["sha256"] and (destination.exists() or destination.is_symlink()):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            if linked_in_place(relative, "inputs", link_payload):
                if destination.is_symlink() and Path(os.readlink(destination)) == payload / relative:
                    continue
                if destination.exists() or destination.is_symlink():
                    destination.unlink()
                destination.symlink_to(payload / relative)
                linked.append(str(relative))
            else:
                if destination.exists() or destination.is_symlink():
                    destination.unlink()
                shutil.copy2(payload / relative, destination)
                destination.chmod(0o664)
                if relative.suffix == ".json":
                    rewrite_text(destination, replace)
                elif relative.suffix in USD:
                    usd.append(destination)
                copied.append(str(relative))
        if usd:
            rewrite_usd_layers(usd, [tuple(pair) for pair in receipt["substitutions"]], attempt / "venv/bin/python")
        # relocation changed the copies' bytes; digests in the copied JSON that name payload files are rebound to the attempt's copies, as hydration does
        relocated = [p for p in copied if p.endswith(".json") or Path(p).suffix in USD]
        if relocated:
            now = {p: {"before": manifest["files"]["attempt/" + p]["sha256"], "after": digest(attempt / p), "kind": "json" if p.endswith(".json") else "usd"} for p in relocated}
            rewritten = {**receipt.get("rewritten", {}), **now}
            rebind_hydrated_hashes(attempt, manifest, [attempt / p for p in relocated if p.endswith(".json")], rewritten)
            receipt["rewritten"] = rewritten
        for path in [attempt / p for p in linked + copied]:
            owner = attempt.stat()
            os.lchown(path, owner.st_uid, owner.st_gid)
        receipt["publication_manifest_sha256"] = manifest_sha
        receipt.setdefault("reseals", []).append({"utc": utc(), "manifest_sha256": manifest_sha, "linked": linked, "copied": copied, "delta": {k: len(v) for k, v in delta.items()}})
        atomic_json(hydration, receipt)
        owner = attempt.stat()
        os.chown(hydration, owner.st_uid, owner.st_gid)
        refreshed.append({"attempt": str(attempt), "linked": len(linked), "copied": len(copied)})
        print(f"[reseal] attempt {attempt.name}: linked={len(linked)} copied={len(copied)} usd_relocated={len(usd)}", flush=True)
    return refreshed


def lock(version, keep_package_writable):
    subprocess.run(["chown", "-R", "root:jwst", str(version)], check=True)
    if keep_package_writable and (version / "package").is_dir():
        subprocess.run(["chown", "-R", "apmc5:jwst", str(version / "package")], check=True)
        subprocess.run(["chmod", "-R", "u+w,a+rX", str(version / "package")], check=True)
        prune = ["-path", str(version / "package"), "-prune", "-o"]
    else:
        prune = []
    subprocess.run(["find", str(version), *prune, "-exec", "chmod", "a-w", "{}", "+"], check=True)
    subprocess.run(["chmod", "a+rX,a-w", str(version)], check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("version", type=Path, help="the version directory, <assets>/<group>/<deliverable>/versions/<version>")
    p.add_argument("--note", required=True, help="what the amendment changed, recorded in PUBLICATION.json and DELIVERABLE.json")
    p.add_argument("--decision", default="D-apmc5-281", help="the decision entry that authorises the amendment")
    p.add_argument("--repin-targets", action="store_true", help="observatory: update the reconstructed-target pins in package/config before sealing")
    p.add_argument("--refresh-attempts", action="store_true", help="observatory: bring hydrated attempts to the amended payload")
    p.add_argument("--lock", action="store_true", help="root-own the version and drop write bits afterwards")
    p.add_argument("--keep-package-writable", action="store_true", help="with --lock, leave package/ writable by apmc5 while the repair continues")
    a = p.parse_args(argv)
    if os.geteuid() != 0:
        raise SystemExit("run as root: sudo /usr/bin/python3 tools/observatory/reseal_publication.py ...")
    version = a.version.resolve()
    deliverable = version.parent.parent
    record_path = deliverable / "DELIVERABLE.json"
    if version.parent.name != "versions" or not record_path.is_file():
        raise SystemExit(f"{version} is not <deliverable>/versions/<version> with a DELIVERABLE.json")
    cache = StatCache(CACHE_ROOT / f"{deliverable.parent.name}__{deliverable.name}__{version.name}.json")
    external = StatCache(CACHE_ROOT / "external_files.json")
    started = utc()
    print(f"[reseal] start {version} note={a.note!r} by={os.environ.get('SUDO_USER') or getpass.getuser()}", flush=True)
    package = version / "package"
    if a.repin_targets:
        repin_targets(package, external)
    rows, delta = hash_version(version, cache)
    rows_by_path = {row["path"]: row for row in rows}
    manifest_sha_handoff = None
    previous = {}
    if (version / "handoff/manifest.json").is_file():
        previous = json.loads((version / "handoff/manifest.json").read_text())["files"]
        handoff, manifest_sha_handoff = reseal_handoff(version, package, external, rows_by_path)
    rows = [rows_by_path[k] for k in sorted(rows_by_path)]
    with tempfile.NamedTemporaryFile("w", dir=version, delete=False, newline="", prefix=".PUBLICATION_MANIFEST.") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
        tmp = handle.name
    os.chmod(tmp, 0o444)
    os.replace(tmp, version / "PUBLICATION_MANIFEST.csv")
    manifest_sha = digest(version / "PUBLICATION_MANIFEST.csv")
    publication = json.loads((version / "PUBLICATION.json").read_text())
    publication["files"], publication["total_bytes"], publication["manifest_sha256"] = len(rows), sum(r["bytes"] for r in rows), manifest_sha
    amendment = {"utc": utc(), "decision": a.decision, "by": os.environ.get("SUDO_USER") or getpass.getuser(), "note": a.note, "changed": delta["changed"][:200], "added": len(delta["added"]), "removed": delta["removed"][:200], "handoff_manifest_sha256": manifest_sha_handoff}
    publication.setdefault("amendments", []).append(amendment)
    atomic_json(version / "PUBLICATION.json", publication)
    record = json.loads(record_path.read_text())
    for entry in record["versions"]:
        if entry["path"] == f"versions/{version.name}":
            entry["files"], entry["total_bytes"], entry["manifest_sha256"] = publication["files"], publication["total_bytes"], manifest_sha
            entry.setdefault("amended_utc", []).append(amendment["utc"])
    record["updated_utc"] = amendment["utc"]
    atomic_json(record_path, record)
    refreshed = refresh_attempts(version, handoff, manifest_sha_handoff, delta, previous) if a.refresh_attempts and manifest_sha_handoff else []
    cache.save()
    external.save()
    if a.lock:
        lock(version, a.keep_package_writable)
    receipt = {"schema": "reseal-receipt-v1", "started_utc": started, "finished_utc": utc(), "version": str(version), "amendment": amendment, "delta": {k: len(v) for k, v in delta.items()}, "added_sample": delta["added"][:50], "refreshed_attempts": refreshed, "manifest_sha256": manifest_sha}
    out = CACHE_ROOT / "receipts" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{deliverable.name}_{version.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1) + "\n")
    print(f"[reseal] done files={len(rows)} changed={len(delta['changed'])} added={len(delta['added'])} removed={len(delta['removed'])} manifest={manifest_sha[:16]} receipt={out}", flush=True)


if __name__ == "__main__":
    main()
