"""Source-preserving downloads with manifests and cache verification."""

from __future__ import annotations

import csv
import json
import re
import time
import uuid
from pathlib import Path

import requests

from .common import atomic_json, knob, sha256, utc


def shared_record(url, path, metadata=None):
    """Verify one input held in a read-only shared raw dataset against that dataset's manifest row, writing nothing beside it."""
    path = Path(path)
    manifest = Path(knob("OBS_RAW_MANIFEST", "/data/shared/raw/manifest.csv"))
    relpath = path.relative_to(manifest.parent).as_posix()
    with manifest.open(newline="", encoding="utf-8") as stream:
        row = next((r for r in csv.DictReader(stream) if r["relpath"] == relpath), None)
    if row is None:
        raise ValueError(f"shared input {path} has no row in {manifest}")
    if row["source_url"] != url:
        raise ValueError(f"shared input {path} was retrieved from {row['source_url']}, not the configured {url}")
    digest = sha256(path)
    if digest != row["sha256"] or path.stat().st_size != int(row["bytes"]):
        raise ValueError(f"shared input identity mismatch: {path} sha256 {digest} bytes {path.stat().st_size} against {row['sha256']} {row['bytes']}")
    print(f"[source shared] path={path} retrieved_at={row['retrieved_at_utc']} manifest={manifest}", flush=True)
    return {"url": url, "retrieved_at": row["retrieved_at_utc"], "path": str(path), "bytes": int(row["bytes"]), "sha256": digest, "request_data": None, "shared_manifest": str(manifest), **(metadata or {})}


def relocated_digest(path, published_sha256):
    """The digest a published text record was rebound to when it moved into a shared raw dataset, from that dataset's provenance record; None when the file did not move with exactly that published digest."""
    manifest = Path(knob("OBS_RAW_MANIFEST", "/data/shared/raw/manifest.csv"))
    root = manifest.parent
    path = Path(path)
    if not path.is_relative_to(root):
        return None
    relpath = path.relative_to(root).as_posix()
    record = root / "provenance" / f"{relpath.split('/')[0]}_record.json"
    if not record.is_file():
        return None
    pair = json.loads(record.read_text()).get("relocated", {}).get(relpath)
    return pair["sha256"] if pair and pair.get("published_sha256") == published_sha256 else None


def shared_published_inputs(manifest_files, raw_input_dir, shared):
    """Map every published raw input of a subject now held in a shared raw dataset to its shared file, checked against that dataset's manifest row."""
    # a data file carries the published digest; a text record that names its own location was relocated when it moved, and the dataset's
    # provenance record lists its published and shared digests; a dataset that keeps provenance in its manifest rows (naif_spice) has no JSON records
    if not shared:
        return {}
    manifest = Path(knob("OBS_RAW_MANIFEST", "/data/shared/raw/manifest.csv"))
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = {row["relpath"]: row for row in csv.DictReader(stream)}
    relocated = {}
    for directory in shared.values():
        dataset = Path(directory).relative_to(manifest.parent).parts[0] if Path(directory).is_relative_to(manifest.parent) else None
        record = manifest.parent / "provenance" / f"{dataset}_record.json"
        if dataset and record.is_file():
            relocated.update(json.loads(record.read_text()).get("relocated", {}))
    mapped, missing, changed = {}, [], []
    for rel, item in manifest_files.items():
        parts = Path(rel).parts
        if len(parts) < 4 or parts[0] != "attempt" or parts[1] != raw_input_dir or parts[2] not in shared:
            continue
        path = Path(shared[parts[2]]).joinpath(*parts[3:])
        relpath = path.relative_to(manifest.parent).as_posix() if path.is_relative_to(manifest.parent) else None
        row = rows.get(relpath)
        if path.suffix == ".json" and not path.exists() and row is None:
            continue
        if not path.is_file() or row is None:
            missing.append(str(path))
            continue
        verbatim = row["sha256"] == item["sha256"] and int(row["bytes"]) == item["bytes"]
        moved = relocated.get(relpath) == {"published_sha256": item["sha256"], "sha256": row["sha256"]}
        if not (verbatim or moved) or path.stat().st_size != int(row["bytes"]):
            changed.append(str(path))
        else:
            mapped[rel] = str(path)
    if missing or changed:
        raise ValueError(f"shared raw inputs do not hold the published bytes: missing={len(missing)} {missing[:3]} changed={len(changed)} {changed[:3]} manifest={manifest}")
    print(f"[source shared] published raw inputs held in shared datasets files={len(mapped)} subjects={sorted(shared)} manifest={manifest}", flush=True)
    return mapped


def fetch(url, path, metadata=None, data=None, headers=None):
    """Retain one input with its source manifest; extra request headers (a descriptive user agent for hosts that refuse the library default) are recorded, never secrets."""
    path = Path(path)
    manifest = path.with_name(path.name + ".source.json")
    if path.exists() and manifest.exists():
        record = json.loads(manifest.read_text())
        if record["url"] == url and record.get("request_data") == data and sha256(path) == record["sha256"]:
            print(f"[source hit] path={path} retrieved_at={record['retrieved_at']} age_s={time.time() - path.stat().st_mtime:.1f}", flush=True)
            return record
        raise ValueError(f"cached input identity mismatch: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = utc()
    print(f"[source download] url={url} retrieved_at={stamp} path={path}", flush=True)
    tmp = path.with_name(path.name + ".part")
    partial_manifest = path.with_name(path.name + ".part.source.json")
    retries = knob("OBS_DOWNLOAD_RETRIES", 3)
    for attempt in range(retries + 1):
        last = time.monotonic()
        response = None
        offset = 0
        headers = {"Accept-Encoding": "identity", **(headers or {})}
        partial = json.loads(partial_manifest.read_text()) if partial_manifest.exists() else {}
        if tmp.exists():
            resumable = (
                tmp.stat().st_size > 0 and data is None and partial.get("url") == url and partial.get("request_data") == data and partial.get("validator")
            )
            if resumable:
                offset = tmp.stat().st_size
                headers.update(Range=f"bytes={offset}-", **{"If-Range": partial["validator"]})
                print(f"[source resume] path={path} offset={offset} validator={partial['validator']}", flush=True)
            else:
                preserved = tmp.with_name(tmp.name + ".unverified." + uuid.uuid4().hex)
                tmp.replace(preserved)
                print(f"[source partial retained] path={preserved} reason=no verified range-resume identity", flush=True)
        try:
            with requests.request(
                "GET" if data is None else "POST",
                url,
                data=data,
                headers=headers,
                stream=True,
                timeout=(knob("OBS_CONNECT_STALL_S", 30), knob("OBS_READ_STALL_S", 120)),
            ) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0))
                etag = response.headers.get("ETag", "")
                validator = (etag if not etag.startswith("W/") else "") or response.headers.get("Last-Modified")
                if response.status_code == 206:
                    interval = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not offset or not interval or int(interval.group(1)) != offset or validator != partial["validator"]:
                        raise ValueError("server returned an inconsistent partial-content identity")
                    total = int(interval.group(3))
                    mode = "ab"
                else:
                    if offset:
                        print(f"[source resume reset] path={path} status={response.status_code} reason=server returned a complete representation", flush=True)
                    offset = 0
                    mode = "wb"
                atomic_json(
                    partial_manifest,
                    {"url": url, "request_data": data, "retrieved_at": partial.get("retrieved_at", stamp), "validator": validator, "expected_bytes": total},
                )
                count = offset
                with tmp.open(mode) as f:
                    for block in response.iter_content(knob("OBS_DOWNLOAD_BLOCK_BYTES", 1048576)):
                        f.write(block)
                        count += len(block)
                        if time.monotonic() - last >= knob("OBS_DOWNLOAD_PROGRESS_S", 10):
                            print(f"[source progress] path={path} bytes={count} content_length={total}", flush=True)
                            last = time.monotonic()
                if total and count != total and response.headers.get("Content-Encoding", "identity") == "identity":
                    raise requests.exceptions.ChunkedEncodingError(f"incomplete bytes={count} expected={total}")
            break
        except requests.exceptions.RequestException as exc:
            status = response.status_code if response is not None else None
            transient = (status is None or status < 400 or status in (408, 429, 500, 502, 503, 504)) and not isinstance(
                exc, (requests.exceptions.SSLError, requests.exceptions.InvalidURL, requests.exceptions.InvalidSchema, requests.exceptions.MissingSchema)
            )
            failure = {
                "url": url,
                "request_data": data,
                "retrieved_at": stamp,
                "attempt": attempt,
                "http_status": status,
                "exception": f"{type(exc).__name__}: {exc}",
                "partial_bytes": tmp.stat().st_size if tmp.exists() else 0,
                "will_retry": transient and attempt < retries,
            }
            if response is not None and status >= 400:
                failure["response_body"] = response.text
            atomic_json(path.with_name(path.name + f".failure.{attempt}.json"), failure)
            print(f"[source transfer error] path={path} details={json.dumps(failure)}", flush=True)
            if not failure["will_retry"]:
                raise
            retry_after = response.headers.get("Retry-After", "") if response is not None else ""
            delay = float(retry_after) if retry_after.isdigit() else knob("OBS_DOWNLOAD_RETRY_BACKOFF_S", 2.0) * (attempt + 1)
            print(f"[source retry] path={path} attempt={attempt + 1} backoff_s={delay}", flush=True)
            time.sleep(delay)
    tmp.replace(path)
    record = {
        "url": url,
        "retrieved_at": stamp,
        "path": str(path),
        "bytes": count,
        "sha256": sha256(path),
        "request_data": data,
        "request_headers": headers or {},
        **(metadata or {}),
    }
    atomic_json(manifest, record)
    partial_manifest.unlink(missing_ok=True)
    print(f"[source ready] path={path} bytes={count} sha256={record['sha256']}", flush=True)
    return record
