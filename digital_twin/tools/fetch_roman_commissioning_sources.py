#!/usr/bin/env python3
"""Fetch the Roman commissioning sources named in config/targets/roman/commissioning_sources.yaml into a new private intake: the NASA GLB with its glTF inventory, the technical-information repository at a resolved commit, the SVS 14971 final-configuration files, the Horizons -211 trajectory from its coverage start with the object record, and a snapshot of every page mission_state_2026.yaml cites. Every file lands with bytes, sha256, URL, response headers and retrieved-at time in intake.json, plus raw-manifest rows and intake records ready for the administrator install."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import requests  # HTTP downloads with a per-read stall window
import yaml  # source list and mission-state rows
from tqdm.auto import tqdm  # byte progress for large downloads

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))
from dtlib import flightstate, gltf_inventory  # noqa: E402


def knob(name: str, default: str) -> str:
    """Read one environment knob with its documented default."""
    return os.environ.get(name, default)


SOURCES = Path(knob("DT_ROMAN_SOURCES", str(PACKAGE / "config/targets/roman/commissioning_sources.yaml")))
MISSION_STATE = Path(knob("DT_ROMAN_MISSION_STATE", str(PACKAGE / "config/targets/roman/mission_state_2026.yaml")))
CONNECT_TIMEOUT_S = float(knob("DT_FETCH_CONNECT_TIMEOUT_S", "30"))
# a stall window: the longest wait for the next bytes of a live download, never a cap on its total duration
STALL_S = float(knob("DT_FETCH_STALL_S", "120"))
CHUNK_BYTES = int(knob("DT_FETCH_CHUNK_BYTES", str(8 << 20)))
PROGRESS_EVERY_BYTES = int(knob("DT_FETCH_PROGRESS_EVERY_BYTES", str(512 << 20)))
HORIZONS_STEP = knob("DT_ROMAN_HORIZONS_STEP", "1 h")
HORIZONS_STOP_TDB = knob("DT_ROMAN_HORIZONS_STOP_TDB", "2027-03-01 00:00:00")
HORIZONS_PROBE_START = knob("DT_ROMAN_HORIZONS_PROBE_START", "2026-08-01")
HORIZONS_HTTP_DEADLINE_S = float(knob("DT_HORIZONS_TIMEOUT_S", "300"))
USER_AGENT = knob("DT_FETCH_USER_AGENT", "jwst-inspect-digital-twin/1.0 (G1-25 source intake)")


def utc_now() -> str:
    """Retrieval stamp in UTC."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    """Digest of the bytes on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Intake:
    """Collects every fetched file with its provenance and writes intake.json atomically after each addition."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.files: list[dict] = []
        self.notes: dict = {}

    def add(self, path: Path, *, url: str, dataset: str, raw_relpath: str, retrieved_at: str, headers: dict | None = None, kind: str) -> dict:
        row = {"file": str(path.relative_to(self.root)), "dataset": dataset, "raw_relpath": raw_relpath, "kind": kind, "bytes": path.stat().st_size, "sha256": sha256_file(path), "source_url": url, "retrieved_at_utc": retrieved_at, "headers": headers or {}}
        self.files.append(row)
        self.save()
        print(f"[INTAKE add] {row['file']} bytes={row['bytes']:,} sha256={row['sha256'][:16]} dataset={dataset} raw={raw_relpath}", flush=True)
        return row

    def save(self) -> None:
        doc = {"schema": "dt-raw-intake-v2", "target": "roman", "intake": str(self.root), "staged_utc": self.notes.get("staged_utc"), "files": self.files, "notes": self.notes}
        tmp = self.root / "intake.json.tmp"
        tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.root / "intake.json")


def download(url: str, dest: Path, session: requests.Session) -> tuple[str, dict]:
    """Stream one URL to disk through a .part file; a read that brings no bytes for the stall window fails loudly."""
    retrieved_at = utc_now()
    print(f"[FETCH start] url={url} retrieved_at={retrieved_at} dest={dest} stall_s={STALL_S}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    with session.get(url, stream=True, timeout=(CONNECT_TIMEOUT_S, STALL_S)) as response:
        response.raise_for_status()
        headers = {k: response.headers[k] for k in ("Content-Type", "Content-Length", "Last-Modified", "ETag") if k in response.headers}
        total = int(response.headers.get("Content-Length", "0")) or None
        done, next_print = 0, PROGRESS_EVERY_BYTES
        with part.open("wb") as handle, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name, mininterval=5) as bar:
            for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
                handle.write(chunk)
                done += len(chunk)
                bar.update(len(chunk))
                if done >= next_print:
                    print(f"[FETCH progress] {dest.name} {done:,}/{total or 0:,} B elapsed_s={time.time() - t0:.0f}", flush=True)
                    next_print += PROGRESS_EVERY_BYTES
    if total is not None and done != total:
        raise RuntimeError(f"{url}: received {done:,} B against Content-Length {total:,} B")
    part.replace(dest)
    print(f"[FETCH done] {dest.name} bytes={done:,} elapsed_s={time.time() - t0:.1f} last_modified={headers.get('Last-Modified')} etag={headers.get('ETag')}", flush=True)
    return retrieved_at, headers


def slug(url: str) -> str:
    """Stable file name for a cited page: host and path words plus a short digest of the full URL."""
    parsed = urlparse(url)
    words = re.sub(r"[^a-z0-9]+", "_", (parsed.netloc + parsed.path).lower()).strip("_")[-80:]
    return f"{words}__{hashlib.sha256(url.encode()).hexdigest()[:8]}"


def horizons_coverage_start(api_url: str, command: str, session: requests.Session) -> str:
    """Ask Horizons for a sample before launch and read the coverage start it reports for the target."""
    params = {"format": "text", "COMMAND": f"'{command}'", "OBJ_DATA": "'NO'", "MAKE_EPHEM": "'YES'", "EPHEM_TYPE": "'VECTORS'", "CENTER": "'500@10'", "START_TIME": f"'{HORIZONS_PROBE_START}'", "STOP_TIME": f"'{HORIZONS_PROBE_START} 01:00'", "STEP_SIZE": "'1 h'"}
    text = session.get(api_url, params=params, timeout=(CONNECT_TIMEOUT_S, HORIZONS_HTTP_DEADLINE_S)).text
    match = re.search(r"prior to A\.D\. (\d{4})-([A-Z]{3})-(\d{2}) (\d{2}:\d{2}:\d{2})", text)
    if not match:
        raise RuntimeError(f"Horizons did not report a coverage start for {command}: {text[:600]}")
    year, mon, day, clock = match.groups()
    start = datetime.strptime(f"{year}-{mon.title()}-{day} {clock}", "%Y-%b-%d %H:%M:%S")
    # first whole minute inside coverage (the reported bound carries fractional seconds), so the table starts on a sample Horizons serves
    start = (start + timedelta(minutes=1)).replace(second=0)
    return start.strftime("%Y-%m-%d %H:%M:%S")


def write_records(root: Path, files: list[dict], stamp: str) -> list[Path]:
    """One provenance record per raw dataset, carrying each file's digest, URL, retrieval time and response headers."""
    by_dataset: dict[str, list[dict]] = {}
    for row in files:
        by_dataset.setdefault(row["dataset"], []).append(row)
    written = []
    for dataset, rows in by_dataset.items():
        doc = {
            "schema": "dt-raw-intake-record-v1",
            "dataset": dataset,
            "files": [r["raw_relpath"] for r in rows],
            "file_details": {r["raw_relpath"]: {"bytes": r["bytes"], "sha256": r["sha256"], "source_url": r["source_url"], "retrieved_at_utc": r["retrieved_at_utc"], "headers": r.get("headers", {})} for r in rows},
            "sources": [f"tools/fetch_roman_commissioning_sources.py intake roman_v004_{stamp}, sources from {SOURCES.relative_to(PACKAGE)}"],
            "duplicates_not_taken": [],
            "note": "Roman commissioning sources for G1-25: each file fetched with its digest, URL, response headers and retrieval time.",
        }
        path = root / f"{dataset}_commissioning_{stamp[:8]}_record.json"
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intake-root", default=knob("DT_INTAKE_ROOT", f"/data/scratch/{os.environ.get('USER', 'unknown')}/digital_twin/intake"))
    parser.add_argument("--records-only", type=Path, default=None, help="rewrite the provenance records of an existing intake from its intake.json, fetching nothing")
    parser.add_argument("--skip", default=knob("DT_FETCH_SKIP", ""), help="comma list of source ids to skip: geometry, technical_information, final_configuration_animation, trajectory, citations")
    args = parser.parse_args()
    if args.records_only:
        doc = json.loads((args.records_only / "intake.json").read_text(encoding="utf-8"))
        for path in write_records(args.records_only, doc["files"], doc["staged_utc"]):
            print(f"[INTAKE record] {path}", flush=True)
        return 0
    skip = {s for s in args.skip.split(",") if s}
    sources = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))
    state = yaml.safe_load(MISSION_STATE.read_text(encoding="utf-8"))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    date = stamp[:8]
    root = Path(args.intake_root) / f"roman_v004_{stamp}"
    root.mkdir(parents=True, exist_ok=False)
    intake = Intake(root)
    intake.notes.update({"staged_utc": stamp, "sources_file": str(SOURCES.relative_to(PACKAGE)), "sources_sha256": sha256_file(SOURCES), "mission_state_file": str(MISSION_STATE.relative_to(PACKAGE)), "mission_state_sha256": sha256_file(MISSION_STATE), "skipped": sorted(skip)})
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    t0 = time.time()
    print(f"[INTAKE] root={root} sources={SOURCES} mission_state={MISSION_STATE} skip={sorted(skip)} stall_s={STALL_S}", flush=True)

    if "geometry" not in skip:
        geo = sources["geometry"]
        page = root / "geometry" / "commissioning_page.html"
        at, headers = download(geo["linked_from"], page, session)
        intake.add(page, url=geo["linked_from"], dataset=geo["raw_dataset"], raw_relpath=f"roman_geometry/citations_{date}/commissioning_page.html", retrieved_at=at, headers=headers, kind="page_snapshot")
        if geo["url"] not in page.read_text(encoding="utf-8", errors="replace"):
            raise RuntimeError(f"the commissioning page no longer links {geo['url']}")
        glb = root / "geometry" / Path(geo["raw_relpath"]).name
        at, headers = download(geo["url"], glb, session)
        intake.add(glb, url=geo["url"], dataset=geo["raw_dataset"], raw_relpath=geo["raw_relpath"], retrieved_at=at, headers=headers, kind="geometry")
        print(f"[INVENTORY start] {glb}", flush=True)
        inv = gltf_inventory.inventory(glb)
        inv_path = root / "geometry" / "gltf_inventory.json"
        inv_path.write_text(json.dumps(inv, indent=1) + "\n", encoding="utf-8")
        intake.notes["gltf_inventory"] = {"path": str(inv_path.relative_to(root)), "counts": inv["counts"], "triangles": inv["triangles"], "world_extent_gltf_frame": inv["world_extent"], "extensions_used": inv["extensions_used"]}
        print(f"[INVENTORY done] counts={inv['counts']} triangles={inv['triangles']:,} extent_gltf={[round(v, 3) for v in inv['world_extent']]} instances={len(inv['instances'])}", flush=True)

    if "technical_information" not in skip:
        tech = sources["technical_information"]
        api = tech["api"]
        commit_doc = session.get(f"{api}/repos/{tech['repository']}/commits/{tech['ref']}", timeout=(CONNECT_TIMEOUT_S, STALL_S)).json()
        commit = commit_doc["sha"]
        print(f"[TECH] repository={tech['repository']} ref={tech['ref']} commit={commit} date={commit_doc['commit']['committer']['date']}", flush=True)
        tarball = root / "technical_information" / "roman-technical-information.tar.gz"
        tar_url = f"{api}/repos/{tech['repository']}/tarball/{commit}"
        at, headers = download(tar_url, tarball, session)
        intake.add(tarball, url=tar_url, dataset=tech["raw_dataset"], raw_relpath=tech["raw_relpath_template"].format(commit=commit), retrieved_at=at, headers=headers, kind="repository_snapshot")
        intake.notes["technical_information"] = {"repository": tech["repository"], "commit": commit, "commit_date": commit_doc["commit"]["committer"]["date"]}

    if "final_configuration_animation" not in skip:
        svs = sources["final_configuration_animation"]
        api_path = root / "svs_14971" / "svs_14971_api.json"
        at, headers = download(svs["api"], api_path, session)
        intake.add(api_path, url=svs["api"], dataset=svs["raw_dataset"], raw_relpath=svs["raw_relpath_template"].format(filename="svs_14971_api.json"), retrieved_at=at, headers=headers, kind="page_snapshot")
        record = json.loads(api_path.read_text(encoding="utf-8"))
        urls = {item["instance"]["filename"]: item["instance"]["url"] for group in record["media_groups"] for item in group.get("items", []) if item.get("instance", {}).get("filename")}
        for filename in svs["files"]:
            if filename not in urls:
                raise RuntimeError(f"SVS 14971 no longer lists {filename}; it lists {sorted(urls)}")
            dest = root / "svs_14971" / filename
            at, headers = download(urls[filename], dest, session)
            intake.add(dest, url=urls[filename], dataset=svs["raw_dataset"], raw_relpath=svs["raw_relpath_template"].format(filename=filename), retrieved_at=at, headers=headers, kind="visual_reference")
        intake.notes["svs_14971"] = {"release_date": record.get("release_date"), "title": record.get("title")}

    if "trajectory" not in skip:
        traj = sources["trajectory"]
        api_url, command = traj["api"], traj["command"]
        start = horizons_coverage_start(api_url, command, session)
        print(f"[HORIZONS] command={command} coverage_start_tdb={start} stop_tdb={HORIZONS_STOP_TDB} step={HORIZONS_STEP}", flush=True)
        tdir = root / "horizons"
        record_url = f"{api_url}?format=text&COMMAND=%27{command}%27&OBJ_DATA=%27YES%27&MAKE_EPHEM=%27NO%27"
        record_path = tdir / "roman_object_record.txt"
        at, headers = download(record_url, record_path, session)
        intake.add(record_path, url=record_url, dataset=traj["raw_dataset"], raw_relpath=traj["raw_relpath_template"].format(date=date, filename=record_path.name), retrieved_at=at, headers=headers, kind="ephemeris_record")
        record_text = record_path.read_text(encoding="utf-8")
        tracking = re.search(r"Last tracking data was\s+([A-Za-z]+ \d+)", record_text)
        solution = re.search(r"Post-launch trajectory from (.+?) on (\d{4}-[A-Za-z]{3}-\d{2})", record_text)
        revised = re.search(r"Revised:\s+([A-Za-z]{3} \d{2}, \d{4})", record_text)
        intake.notes["horizons"] = {"coverage_start_tdb": start, "stop_tdb": HORIZONS_STOP_TDB, "step": HORIZONS_STEP, "last_tracking_data": tracking.group(1) if tracking else None, "solution": solution.group(0) if solution else None, "record_revised": revised.group(1) if revised else None}
        manifest = tdir / "fetch_manifest.csv"
        jobs = [(name, command, center) for name, center in traj["centers"].items() if name.startswith("roman_")] + [("earth_vectors_sun", traj["earth_command"], traj["centers"]["earth_vectors_sun"])]
        for dataset, cmd, center in jobs:
            frame = flightstate.fetch_horizons_vectors(api_url=api_url, command=cmd, center=center, start_tdb=start, stop_tdb=HORIZONS_STOP_TDB, step=HORIZONS_STEP, dataset=dataset, out_csv=tdir / f"{dataset}.csv", raw_dir=tdir, manifest_csv=manifest, timeout_s=HORIZONS_HTTP_DEADLINE_S)
            rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
            for path in (tdir / f"{dataset}.txt", tdir / f"{dataset}.csv"):
                row = [r for r in rows if r["path"] == str(path)][-1]
                intake.add(path, url=row["source"], dataset=traj["raw_dataset"], raw_relpath=traj["raw_relpath_template"].format(date=date, filename=path.name), retrieved_at=row["retrieved_at_utc"], kind="ephemeris")
            print(f"[HORIZONS] {dataset} rows={len(frame)} first={frame['datetime_tdb'].iloc[0]} last={frame['datetime_tdb'].iloc[-1]}", flush=True)

    if "citations" not in skip:
        cit = sources["citations"]
        urls = sorted({src["url"] for row in state["attributes"].values() for src in row.get("sources", [])})
        cited = {}
        for url in tqdm(urls, desc="citations"):
            suffix = ".pdf" if urlparse(url).path.lower().endswith(".pdf") else (".txt" if "horizons.api" in url else ".html")
            name = slug(url)
            dest = root / "citations" / f"{name}{suffix}"
            at, headers = download(url, dest, session)
            intake.add(dest, url=url, dataset=cit["raw_dataset"], raw_relpath=cit["raw_relpath_template"].format(date=date, name=name).replace(".html", suffix), retrieved_at=at, headers=headers, kind="citation_snapshot")
            cited[url] = {"file": str(dest.relative_to(root)), "retrieved_at_utc": at}
        intake.notes["citations"] = cited

    raw_rows = root / "raw_manifest_rows.csv"
    with raw_rows.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "relpath", "bytes", "sha256", "source_url", "retrieved_at_utc"])
        for row in intake.files:
            writer.writerow([row["dataset"], row["raw_relpath"], row["bytes"], row["sha256"], row["source_url"], row["retrieved_at_utc"]])
    records = write_records(root, intake.files, stamp)
    intake.save()
    total = sum(r["bytes"] for r in intake.files)
    print(f"[INTAKE done] root={root} files={len(intake.files)} bytes={total:,} raw_rows={raw_rows} records={[p.name for p in records]} elapsed_s={time.time() - t0:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
