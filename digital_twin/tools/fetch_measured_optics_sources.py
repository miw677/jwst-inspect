#!/usr/bin/env python3
"""Fetch the sources config/targets/jwst/measured_optics_sources_v1.yaml names into a private intake for the reopened G1-11S question: STScI's Pandeia reference data from its Box share, NASA's rip-stop seam photograph, and the October 2019 sunshield deployment photographs from Wikimedia Commons checked against Commons' own sha1. Every file lands with bytes, sha256, URL, response headers and retrieval time in intake.json, beside per-dataset intake records, the raw-manifest rows and the administrator's install script."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import requests  # HTTP downloads with a per-read stall window
import yaml  # the source list
from tqdm.auto import tqdm  # per-file byte progress

PACKAGE = Path(__file__).resolve().parents[1]


def knob(name: str, default: str) -> str:
    """Read one environment knob with its documented default."""
    return os.environ.get(name, default)


SOURCES = Path(knob("DT_MO_SOURCES", str(PACKAGE / "config/targets/jwst/measured_optics_sources_v1.yaml")))
INTAKE_ROOT = Path(knob("DT_MO_INTAKE_ROOT", f"/data/scratch/{os.environ.get('USER', 'unknown')}/digital_twin/intakes"))
SHARED_RAW = Path(knob("DT_SHARED_RAW", "/data/shared/raw"))
CONNECT_TIMEOUT_S = float(knob("DT_FETCH_CONNECT_TIMEOUT_S", "30"))
# a stall window: the longest wait for the next bytes of a live download, never a cap on its total duration
STALL_S = float(knob("DT_FETCH_STALL_S", "120"))
# Commons and Flickr answer 429 to clients that ask too often; downloads from one host are spaced by this much
SPACING_S = float(knob("DT_FETCH_SPACING_S", "30"))
RETRIES = int(knob("DT_FETCH_RETRIES", "4"))
BACKOFF_S = float(knob("DT_FETCH_BACKOFF_S", "120"))
CHUNK_BYTES = int(knob("DT_FETCH_CHUNK_BYTES", str(4 << 20)))
USER_AGENT = knob("DT_FETCH_USER_AGENT", "jwst-inspect-digital-twin/1.0 (research intake; contact apmc5)")
COMMONS_API = knob("DT_COMMONS_API", "https://commons.wikimedia.org/w/api.php")


def utc_now() -> str:
    """Retrieval stamp in UTC."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def digest(path: Path, algorithm: str = "sha256") -> str:
    """Digest of the bytes on disk."""
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def request(session: requests.Session, url: str, **kwargs) -> requests.Response:
    """GET with bounded, visible retries on 429 and 5xx; any other failure is raised at once."""
    for attempt in range(RETRIES + 1):
        response = session.get(url, timeout=(CONNECT_TIMEOUT_S, STALL_S), **kwargs)
        if response.status_code != 429 and response.status_code < 500:
            response.raise_for_status()
            return response
        wait = BACKOFF_S * (attempt + 1)
        print(f"[FETCH retry] url={url} http={response.status_code} attempt={attempt + 1}/{RETRIES} wait_s={wait:.0f}", flush=True)
        response.close()
        if attempt == RETRIES:
            response.raise_for_status()
        time.sleep(wait)
    raise RuntimeError(f"{url}: no response after {RETRIES} retries")


def download(session: requests.Session, url: str, dest: Path) -> tuple[str, dict]:
    """Stream one URL to disk through a .part file and check its length."""
    retrieved_at = utc_now()
    print(f"[FETCH start] url={url} retrieved_at={retrieved_at} dest={dest} stall_s={STALL_S}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    with request(session, url, stream=True) as response:
        headers = {k: response.headers[k] for k in ("Content-Type", "Content-Length", "Last-Modified", "ETag") if k in response.headers}
        if "text/html" in headers.get("Content-Type", ""):
            raise RuntimeError(f"{url} answered with an HTML page, not the file; refusing to record it")
        total = int(response.headers.get("Content-Length", "0")) or None
        done = 0
        with part.open("wb") as handle, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name, mininterval=5) as bar:
            for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
                handle.write(chunk)
                done += len(chunk)
                bar.update(len(chunk))
    if total is not None and done != total:
        raise RuntimeError(f"{url}: received {done:,} B against Content-Length {total:,} B")
    part.replace(dest)
    print(f"[FETCH done] {dest.name} bytes={done:,} elapsed_s={time.time() - t0:.1f}", flush=True)
    return retrieved_at, headers


def resolve_box(session: requests.Session, entry: dict) -> str:
    """The direct download URL of one named file in a public Box share."""
    page = request(session, entry["share_url"]).text
    shared = re.search(r'"sharedName":"([a-z0-9]+)"', page)
    item = re.search(r'"typedID":"(f_\d+)"[^{}]*?"name":"' + re.escape(entry["file_name"]) + '"', page) or re.search(r'"name":"' + re.escape(entry["file_name"]) + r'"[^{}]*?"typedID":"(f_\d+)"', page)
    if not shared or not item:
        raise RuntimeError(f"{entry['share_url']} does not list {entry['file_name']} in a form this tool reads")
    base = re.match(r"(https://[^/]+)", entry["share_url"]).group(1)
    return f"{base}/index.php?rm=box_download_shared_file&shared_name={shared.group(1)}&file_id={item.group(1)}"


def commons_info(session: requests.Session, title: str) -> dict:
    """Commons' own record of one file: URL, size, sha1 and the licence and credit metadata."""
    params = {"action": "query", "titles": title, "prop": "imageinfo", "iiprop": "url|size|sha1|extmetadata|timestamp", "format": "json"}
    pages = request(session, COMMONS_API, params=params).json()["query"]["pages"]
    page = next(iter(pages.values()))
    if "imageinfo" not in page:
        raise RuntimeError(f"Commons has no file {title!r}")
    info = page["imageinfo"][0]
    meta = {k: re.sub(r"<[^>]+>", "", str(v.get("value") or "")).strip() for k, v in info.get("extmetadata", {}).items()}
    return {"url": info["url"], "width": info["width"], "height": info["height"], "bytes": info["size"], "sha1": info["sha1"], "uploaded_utc": info.get("timestamp"),
            "licence": {"short_name": meta.get("LicenseShortName", ""), "usage_terms": meta.get("UsageTerms", ""), "licence_url": meta.get("LicenseUrl", ""), "attribution_required": meta.get("AttributionRequired", ""),
                        "artist": meta.get("Artist", ""), "credit": meta.get("Credit", ""), "description": meta.get("ImageDescription", "")[:600], "date_original": meta.get("DateTimeOriginal", "")}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--intake", type=Path, default=None, help="resume an existing intake directory instead of starting a new one")
    args = parser.parse_args()
    spec = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))
    if spec.get("schema") != "measured_optics_sources_v1":
        raise SystemExit(f"{SOURCES} is not a measured_optics_sources_v1 list")
    stamp = utc_now().replace("-", "").replace(":", "")
    root = args.intake or INTAKE_ROOT / f"measured_optics_sources_{stamp}"
    files_dir = root / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    state_path = root / "intake.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"schema": "dt-raw-intake-v2", "target": spec["target"], "intake": str(root), "sources_list": str(SOURCES), "sources_sha256": digest(SOURCES), "files": []}
    done = {row["id"]: row for row in state["files"]}
    print(f"[INTAKE start] root={root} sources={SOURCES} entries={len(spec['sources'])} already={len(done)} spacing_s={SPACING_S} retries={RETRIES}", flush=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    last_host_fetch: dict[str, float] = {}
    for entry in tqdm(spec["sources"], desc="sources"):
        dest = files_dir / entry["raw_relpath"]
        if entry["id"] in done and dest.is_file() and digest(dest) == done[entry["id"]]["sha256"]:
            print(f"[INTAKE hit] {entry['id']} already fetched at {done[entry['id']]['retrieved_at_utc']} sha256={done[entry['id']]['sha256'][:16]}", flush=True)
            continue
        extra: dict = {}
        if entry["kind"] == "box_shared":
            url = resolve_box(session, entry)
            licence = entry["licence"]
        elif entry["kind"] == "direct":
            url, licence = entry["url"], entry["licence"]
        elif entry["kind"] == "commons":
            info = commons_info(session, entry["title"])
            url, licence = info["url"], info["licence"]
            extra = {"commons_title": entry["title"], "commons_sha1": info["sha1"], "commons_uploaded_utc": info["uploaded_utc"], "width": info["width"], "height": info["height"]}
        else:
            raise SystemExit(f"{entry['id']}: unknown kind {entry['kind']!r}")
        host = re.match(r"https://([^/]+)", url).group(1)
        wait = SPACING_S - (time.time() - last_host_fetch.get(host, 0.0))
        if wait > 0:
            print(f"[FETCH spacing] host={host} wait_s={wait:.0f}", flush=True)
            time.sleep(wait)
        retrieved_at, headers = download(session, url, dest)
        last_host_fetch[host] = time.time()
        if entry["kind"] == "commons" and digest(dest, "sha1") != extra["commons_sha1"]:
            raise RuntimeError(f"{entry['id']}: sha1 {digest(dest, 'sha1')} differs from Commons' {extra['commons_sha1']}")
        row = {"id": entry["id"], "dataset": entry["dataset"], "raw_relpath": entry["raw_relpath"], "bytes": dest.stat().st_size, "sha256": digest(dest), "source_url": url,
               "cited_by": entry.get("cited_by", ""), "retrieved_at_utc": retrieved_at, "headers": headers, "licence": licence, "role": entry["role"], **extra}
        state["files"] = [r for r in state["files"] if r["id"] != entry["id"]] + [row]
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
        tmp.replace(state_path)
        print(f"[INTAKE add] {entry['id']} bytes={row['bytes']:,} sha256={row['sha256'][:16]} licence={licence.get('short_name')} raw={entry['raw_relpath']}", flush=True)
    write_records(root, state, stamp[:8])
    print(f"[INTAKE done] root={root} files={len(state['files'])} install={root / 'install_raw.sh'}", flush=True)
    return 0


def write_records(root: Path, state: dict, day: str) -> None:
    """One intake record per raw dataset, the raw-manifest rows for every file and record, and the install script."""
    files_dir = root / "files"
    by_dataset: dict[str, list[dict]] = {}
    for row in state["files"]:
        by_dataset.setdefault(row["dataset"], []).append(row)
    rows = [{"dataset": r["dataset"], "relpath": r["raw_relpath"], "bytes": r["bytes"], "sha256": r["sha256"], "source_url": r["source_url"], "retrieved_at_utc": r["retrieved_at_utc"]} for r in state["files"]]
    for dataset, items in by_dataset.items():
        record_rel = f"provenance/{dataset}_g1_11s_{day}_record.json"
        doc = {"schema": "dt-raw-intake-record-v1", "dataset": dataset, "files": [r["raw_relpath"] for r in items],
               "file_details": {r["raw_relpath"]: {k: r[k] for k in ("bytes", "sha256", "source_url", "cited_by", "retrieved_at_utc", "headers") if k in r} | {k: r[k] for k in ("commons_title", "commons_sha1", "commons_uploaded_utc", "width", "height") if k in r} for r in items},
               "sources": [f"tools/fetch_measured_optics_sources.py intake {root.name}, sources from {SOURCES.relative_to(PACKAGE)} (sha256 {state['sources_sha256']})"],
               "licences": {r["raw_relpath"]: {**r["licence"], "role": r["role"]} for r in items},
               "note": "Sources for the reopened G1-11S measured-optics question on JWST v3 (owner instruction of 2026-10-26)."}
        path = files_dir / record_rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        rows.append({"dataset": dataset, "relpath": record_rel, "bytes": path.stat().st_size, "sha256": digest(path), "source_url": f"local-acquisition-record-of:{root.name}", "retrieved_at_utc": max(r["retrieved_at_utc"] for r in items)})
    with (root / "raw_manifest_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "relpath", "bytes", "sha256", "source_url", "retrieved_at_utc"])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["#!/bin/bash", f"# Install intake {root.name} into {SHARED_RAW} and append its manifest rows (administrator). Review, then run: sudo bash {root / 'install_raw.sh'}", "set -euo pipefail",
             f'jwst-raw-lock unlock --reason "G1-11S reopen: land the measured-optics sources of intake {root.name} (owner instruction 2026-10-26)"']
    for row in rows:
        rel = row["relpath"]
        lines.append(f'test ! -e "{SHARED_RAW}/{rel}"')
        lines.append(f'install -D -m 0444 "{files_dir / rel}" "{SHARED_RAW}/{rel}"')
    lines += [f'tail -n +2 "{root / "raw_manifest_rows.csv"}" >> "{SHARED_RAW}/manifest.csv"', f'chmod -R a-w "{SHARED_RAW}/telescope_throughput" "{SHARED_RAW}/telescope_photos/jwst_sunshield"', "jwst-raw-lock lock --baseline", "jwst-raw-lock verify --quick"]
    script = root / "install_raw.sh"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    script.chmod(0o755)
    print(f"[INTAKE records] datasets={len(by_dataset)} manifest_rows={len(rows)} script={script}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
