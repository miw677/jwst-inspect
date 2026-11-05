#!/usr/bin/env python3
"""Amend a published observatory payload with products regenerated in an attempt hydrated from it (D-apmc5-281): copy the named attempt paths into <version>/attempt, reversing the attempt's own relocation in JSON and USD so the payload names payload paths, then verify nothing private or attempt-local remains; reseal_publication.py records the amendment and refreshes hydrated attempts afterwards.

Run as root, so the root-owned payload can be written:

  sudo /usr/bin/python3 tools/observatory/amend_payload.py <versions/<version>> --attempt <attempt> --path outputs/textures --path outputs/solar --path outputs/solar_system_observatory.usdc
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))
from observatory.publication import path_replacer, rewrite_text, rewrite_usd_layers, usd_tool  # noqa: E402

USD = (".usd", ".usda", ".usdc")
TEXT = (".json", ".csv", ".txt", ".mdl", ".vrt")
PRIVATE = re.compile(r"(?:/data/scratch2?|/home)/[A-Za-z0-9._-]+")
SKIPPED_SUFFIXES = (".lock", ".tmp", ".partial", ".relocating")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def relocated_digests(attempt, payload, rewritten):
    """The attempt-copy digest of every relocated JSON or USD copy of a payload file, mapped to the payload digest hydration rebound it from."""
    mapping = {}
    for relative, item in rewritten.items():
        copy = attempt / relative
        if copy.is_file() and not copy.is_symlink() and digest(copy) == item["after"]:
            mapping[item["after"]] = item["before"]
    # copies a reseal refreshed after hydration are absent from the receipt; the payload's JSON set is small enough to compare whole
    for original in payload.rglob("*.json"):
        relative = str(original.relative_to(payload))
        copy = attempt / relative
        if relative in rewritten or not copy.is_file() or copy.is_symlink():
            continue
        mine, theirs = digest(copy), digest(original)
        if mine != theirs:
            mapping[mine] = theirs
    return mapping


def pointers(value):
    """Every {path, sha256} pair a JSON document carries."""
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
            yield value["path"], value["sha256"]
        for child in value.values():
            yield from pointers(child)
    elif isinstance(value, list):
        for child in value:
            yield from pointers(child)


def offending(text, attempt):
    """The private folders and attempt-local paths a published text still names."""
    found = set(PRIVATE.findall(text))
    if str(attempt) in text:
        found.add(str(attempt))
    return sorted(found)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("version", type=Path, help="the published version directory holding attempt/ and handoff/")
    p.add_argument("--attempt", type=Path, required=True, help="an attempt hydrated from this version whose regenerated products are published")
    p.add_argument("--path", action="append", required=True, help="attempt-relative file or directory under outputs/ to publish; repeat the flag")
    a = p.parse_args(argv)
    if os.geteuid() != 0:
        raise SystemExit("run as root: sudo /usr/bin/python3 tools/observatory/amend_payload.py ...")
    version = a.version.resolve()
    attempt = a.attempt.resolve()
    payload = version / "attempt"
    receipt = json.loads((attempt / "hydration.json").read_text())
    if Path(receipt["publication_root"]).resolve() != version:
        raise SystemExit(f"{attempt} was hydrated from {receipt['publication_root']}, not {version}")
    # hydration maps payload prefixes to attempt prefixes; publishing reverses only the ones that land inside this attempt, shared raw inputs keep their shared paths
    reverse = [(target, source) for source, target in receipt["substitutions"] if Path(target) == attempt or attempt in Path(target).parents]
    if not reverse:
        raise SystemExit("the hydration receipt carries no substitution into this attempt")
    # every copy is relocated and verified in a staging tree beside the payload; nothing lands until all of it passes
    staging = version / f".amend_{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    copied, skipped, usd, problems, moves, texts = [], [], [], [], [], []
    substitutions = reverse
    for relative in a.path:
        rel = Path(relative)
        if rel.is_absolute() or rel.parts[0] != "outputs" or ".." in rel.parts:
            raise SystemExit(f"publish attempt outputs only: {relative}")
        source = attempt / rel
        if not source.exists():
            raise SystemExit(f"missing attempt product {source}")
        files = [source] if not source.is_dir() else sorted(path for path in source.rglob("*") if path.is_file() or path.is_symlink())
        for file in files:
            inner = file.relative_to(attempt)
            destination = payload / inner
            if file.is_symlink():
                resolved = file.resolve()
                if resolved == destination or payload in resolved.parents:
                    skipped.append(str(inner))
                    continue
                raise SystemExit(f"{file} links outside the publication ({resolved}); regenerate it as a real file before publishing")
            if file.name.endswith(SKIPPED_SUFFIXES):
                skipped.append(str(inner))
                continue
            staged = staging / inner
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, staged)
            staged.chmod(0o644)
            if staged.suffix in TEXT:
                texts.append((file, staged))
            elif staged.suffix in USD:
                usd.append(staged)
            moves.append((staged, destination))
    interpreter = attempt / "venv/bin/python"
    landing = {str(destination): staged for staged, destination in moves}
    # digests rebind with the paths: a relocated copy's digest maps to its payload digest, and a staged text's digest to its staged bytes, repeated until no staged text changes
    mapping = list(relocated_digests(attempt, payload, receipt.get("rewritten", {})).items())
    origin = {staged: digest(source) for source, staged in texts}
    previous = {}
    for _ in range(int(os.environ.get("AMEND_DIGEST_PASSES", "8"))):
        now = {staged: digest(staged) for _, staged in texts}
        moved = [(origin[staged], now[staged]) for _, staged in texts if origin[staged] != now[staged]]
        moved += [(previous[staged], now[staged]) for _, staged in texts if previous.get(staged, now[staged]) != now[staged]]
        substitutions = reverse + mapping + moved
        replace = path_replacer(substitutions)
        changed = [rewrite_text(staged, replace) for _, staged in texts]
        previous = now
        if not any(changed):
            break
    else:
        raise SystemExit("refused, payload unchanged: staged digests did not settle; a staged record cites itself")
    for source, staged in texts:
        document_text = staged.read_text(errors="replace")
        found = offending(document_text, attempt)
        if found:
            problems.append({"file": str(staged.relative_to(staging)), "names": found})
        if staged.suffix == ".json":
            for path, checksum in pointers(json.loads(document_text)):
                target = landing.get(path, Path(path))
                if Path(target).is_file() and digest(target) != checksum:
                    problems.append({"file": str(staged.relative_to(staging)), "pointer": path, "recorded": checksum, "actual": digest(target)})
                elif not Path(target).is_file() and Path(path).is_relative_to(payload):
                    problems.append({"file": str(staged.relative_to(staging)), "pointer": path, "missing": True})
    if usd:
        counts = rewrite_usd_layers(usd, substitutions, interpreter)
        print(f"[amend] relocated USD layers {json.dumps(counts)[:400]}", flush=True)
        scanned = usd_tool("scan", {"layers": [str(path) for path in usd]}, interpreter)
        for layer, record in scanned.items():
            strings = list(record["asset_paths"]) + [text for _, text in record["strings"]]
            found = sorted({name for text in strings for name in offending(text, attempt)})
            if found:
                problems.append({"file": layer, "names": found})
            missing = sorted(path for path in record["asset_paths"] if path.startswith("/") and not Path(path).exists() and path not in landing)
            if missing:
                problems.append({"file": layer, "missing_asset_paths": missing[:50], "missing_count": len(missing)})
    if problems:
        shutil.rmtree(staging)
        raise SystemExit("refused, payload unchanged: the amendment would name private, attempt-local or missing paths: " + json.dumps(problems)[:4000])
    for staged, destination in moves:
        copied.append({"path": str(destination.relative_to(payload)), "bytes": staged.stat().st_size, "sha256": digest(staged)})
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink() or destination.is_file():
            destination.unlink()
        os.replace(staged, destination)
    shutil.rmtree(staging)
    record = {
        "schema": "observatory-payload-amendment-v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "by": os.environ.get("SUDO_USER") or "root",
        "version": str(version),
        "attempt": str(attempt),
        "reversed_substitutions": reverse,
        "copied": copied,
        "skipped_payload_links": skipped,
    }
    out = Path(os.environ.get("RESEAL_CACHE_ROOT", "/data/shared/ov-cache/digital-twin-demo/reseal")) / "amendments" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{version.parent.parent.name}_{version.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"[amend] done copied={len(copied)} skipped_links={len(skipped)} usd={len(usd)} receipt={out}; run reseal_publication.py next", flush=True)


if __name__ == "__main__":
    main()
