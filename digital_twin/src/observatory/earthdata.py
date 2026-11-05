"""Retain authenticated NASA files without persisting credentials or signed redirects."""

import json
import os
import re
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

from .common import atomic_json, knob, sha256, utc


@contextmanager
def response_for(url, headers):
    host = urlsplit(url).hostname
    if urlsplit(url).scheme != "https" or not host or not host.endswith(".nasa.gov"):
        raise ValueError("NASA acquisition requires an HTTPS NASA source URL")
    path = Path.home() / ".config/earthdata/bearer_token"
    info = path.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise RuntimeError("Earthdata token must be owned by this account with owner-only permissions")
    token = path.read_text().strip()
    session = requests.Session()
    session.trust_env = False
    current = url
    try:
        for _ in range(knob("OBS_EARTHDATA_REDIRECT_LIMIT", 12)):
            parsed = urlsplit(current)
            if parsed.scheme != "https":
                raise RuntimeError("NASA download redirected away from HTTPS")
            sent = {**headers, "Accept-Encoding": "identity"}
            if parsed.hostname in (host, "urs.earthdata.nasa.gov"):
                sent["Authorization"] = "Bearer " + token
            with session.get(
                current, headers=sent, allow_redirects=False, stream=True, timeout=(knob("OBS_CONNECT_STALL_S", 30.0), knob("OBS_READ_STALL_S", 120.0))
            ) as response:
                if response.is_redirect:
                    current = urljoin(current, response.headers["Location"])
                    continue
                if response.status_code not in (200, 206):
                    raise RuntimeError(f"NASA data access failed host={parsed.hostname} status={response.status_code}; run the access verifier")
                yield response
                return
        raise RuntimeError("NASA download exceeded the configured redirect limit")
    except requests.RequestException as exc:
        raise RuntimeError(f"NASA transfer failed with {type(exc).__name__}; resume from the retained partial file") from None
    finally:
        session.close()


def fetch_authenticated(url, path, metadata):
    path = Path(path)
    manifest = path.with_name(path.name + ".source.json")
    if path.exists() and manifest.exists():
        record = json.loads(manifest.read_text())
        if record["url"] != url or record["sha256"] != sha256(path):
            raise RuntimeError(f"NASA source cache identity mismatch: {path}")
        print(f"NASA source hit path={path} retrieved_at={record['retrieved_at']} age_s={time.time() - path.stat().st_mtime:.1f}", flush=True)
        return record
    if path.exists():
        raise RuntimeError(f"NASA source exists without its manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    partial = part.with_name(part.name + ".source.json")
    prior = json.loads(partial.read_text()) if partial.exists() else {}
    offset = part.stat().st_size if part.exists() else 0
    if offset and (prior.get("url") != url or not prior.get("etag")):
        raise RuntimeError(f"partial NASA source has no resumable identity: {part}")
    headers = {"Range": f"bytes={offset}-", "If-Range": prior["etag"]} if offset else {}
    stamp = utc()
    started = time.perf_counter()
    progress = started
    print(f"NASA source download url={url} retrieved_at={stamp} path={path} resume_bytes={offset}", flush=True)
    with response_for(url, headers) as response:
        etag = response.headers.get("ETag")
        total = int(response.headers.get("Content-Length", 0))
        if response.status_code == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not offset or not match or int(match.group(1)) != offset or etag != prior["etag"]:
                raise RuntimeError("NASA partial response changed source identity")
            total = int(match.group(3))
        elif offset:
            raise RuntimeError("NASA did not honor the verified partial range; preserve it and inspect source identity")
        atomic_json(partial, {"url": url, "etag": etag, "retrieved_at": prior.get("retrieved_at", stamp), "expected_bytes": total})
        count = offset
        with part.open("ab" if offset else "wb") as stream:
            for block in response.iter_content(knob("OBS_DOWNLOAD_BLOCK_BYTES", 1048576)):
                if count == 0 and not (block.startswith(b"\x89HDF\r\n\x1a\n") or block[:4] in (b"CDF\x01", b"CDF\x02", b"CDF\x05")):
                    raise RuntimeError("NASA response is not a NetCDF/HDF file")
                stream.write(block)
                count += len(block)
                if time.perf_counter() - progress >= knob("OBS_DOWNLOAD_PROGRESS_S", 10.0):
                    print(f"NASA source progress path={path} bytes={count} expected_bytes={total} elapsed_s={time.perf_counter() - started:.3f}", flush=True)
                    progress = time.perf_counter()
            stream.flush()
            os.fsync(stream.fileno())
        if total and count != total:
            raise RuntimeError(f"NASA download incomplete bytes={count} expected_bytes={total}")
    record = {
        "url": url,
        "path": str(path),
        "bytes": count,
        "sha256": sha256(part),
        "retrieved_at": prior.get("retrieved_at", stamp),
        "completed_at": utc(),
        "etag": etag,
        "metadata": metadata,
        "elapsed_s": time.perf_counter() - started,
    }
    part.replace(path)
    atomic_json(manifest, record)
    partial.unlink(missing_ok=True)
    print(f"NASA source ready path={path} bytes={count} sha256={record['sha256']} elapsed_s={record['elapsed_s']:.3f}", flush=True)
    return record
