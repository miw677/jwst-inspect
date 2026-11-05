#!/usr/bin/env python3
"""Select and download the real reference photos of a telescope for the sponsor brief's photo, original-scene and reconstruction comparison.

The selection is a rule, not a list: the files of one Wikimedia Commons category (where NASA's integration photos are mirrored with their
credits and licences) whose title matches a pattern, taken inside a date window, under an allowed licence and at least a minimum size.
Every download prints its source URL and retrieval time and lands in a staging directory with a manifest of bytes, sha256, licence, credit
and the Commons page, for admin intake into /data/shared/raw/telescope_photos.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def request(url: str):
    """One HTTP request with the project's user agent, bounded by the stall window; a throttled answer is retried after the server's Retry-After, a bounded number of times, each retry printed."""
    import time
    import urllib.error

    req = urllib.request.Request(url, headers={"User-Agent": knob("BRIEF_FETCH_USER_AGENT", "jwst-inspect-digital-twin/1.0 (research)")})
    retries = knob("BRIEF_FETCH_RETRIES", 5)
    for attempt in range(retries + 1):
        try:
            return urllib.request.urlopen(req, timeout=knob("BRIEF_FETCH_STALL_S", 120))
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == retries:
                raise
            wait = float(exc.headers.get("Retry-After") or knob("BRIEF_FETCH_BACKOFF_S", 15.0) * 2**attempt)
            print(f"  throttled HTTP {exc.code} on {url}; retry {attempt + 1}/{retries} after {wait:.0f} s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"{url} is still throttled after {retries} retries")


def category_files(category: str) -> list[dict]:
    """Every file of a Commons category with its original URL, size and licence metadata."""
    rows, cont = [], {}
    while True:
        params = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": category, "gcmtype": "file", "gcmlimit": 200, "prop": "imageinfo",
                  "iiprop": "url|size|sha1|extmetadata", "iiextmetadatafilter": "DateTimeOriginal|LicenseShortName|Credit|Artist|ImageDescription", **cont}
        with request(f"{API}?{urllib.parse.urlencode(params)}") as response:
            data = json.load(response)
        for page in data.get("query", {}).get("pages", {}).values():
            info = page["imageinfo"][0]
            meta = {key: re.sub(r"<[^>]+>", "", value.get("value", "")).strip() for key, value in info.get("extmetadata", {}).items()}
            rows.append({"title": page["title"], "url": info["url"], "page": info["descriptionurl"], "width": info["width"], "height": info["height"], "commons_sha1": info.get("sha1"),
                         "date_taken": meta.get("DateTimeOriginal", ""), "license": meta.get("LicenseShortName", ""), "author": meta.get("Artist", ""), "source": meta.get("Credit", ""),
                         "description": meta.get("ImageDescription", "")[:400]})
        if "continue" not in data:
            return rows
        cont = data["continue"]


def original_date(text: str) -> str | None:
    """The original date as YYYY-MM-DD; Commons writes it either ISO or as 'Taken on 17 December 2020'."""
    iso = re.search(r"\d{4}-\d{2}-\d{2}", text)
    if iso:
        return iso.group(0)
    spelled = re.search(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", text.replace("\xa0", " "))
    if spelled:
        try:
            return dt.datetime.strptime(" ".join(spelled.groups()), "%d %B %Y").replace(tzinfo=dt.UTC).date().isoformat()
        except ValueError:
            return None
    return None


def select(rows: list[dict], pattern: str, start: str, end: str, licenses: list[str], min_pixels: int) -> list[dict]:
    """The rule: title pattern, date window on the original date, allowed licence, minimum pixel count."""
    chosen = []
    for row in rows:
        reasons = []
        if not re.search(pattern, row["title"]):
            continue
        date = original_date(row["date_taken"])
        if date is None or not start <= date <= end:
            reasons.append(f"date {row['date_taken']!r} outside {start}..{end}")
        if row["license"] not in licenses:
            reasons.append(f"licence {row['license']!r} not in {licenses}")
        if row["width"] * row["height"] < min_pixels:
            reasons.append(f"{row['width']}x{row['height']} under {min_pixels} pixels")
        print(f"candidate {row['title']} date={row['date_taken'][:19]} size={row['width']}x{row['height']} licence={row['license']} -> {'refused: ' + '; '.join(reasons) if reasons else 'selected'}", flush=True)
        if not reasons:
            chosen.append(row)
    return chosen


def download(row: dict, out: Path) -> dict:
    """Stream one original to a partial file, check it against Commons' sha1, then move it into place."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", row["title"].removeprefix("File:"))
    retrieved = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    print(f"fetching {row['url']} retrieved_at_utc={retrieved} -> {out / name}", flush=True)
    sha256, sha1, size = hashlib.sha256(), hashlib.sha1(), 0
    partial = out / f"{name}.partial"
    with request(row["url"]) as response, partial.open("wb") as handle:
        while chunk := response.read(knob("BRIEF_FETCH_CHUNK_BYTES", 8 * 2**20)):
            handle.write(chunk)
            sha256.update(chunk)
            sha1.update(chunk)
            size += len(chunk)
    if row["commons_sha1"] and sha1.hexdigest() != row["commons_sha1"]:
        partial.unlink()
        raise SystemExit(f"refused: {row['url']} sha1 {sha1.hexdigest()} differs from Commons' {row['commons_sha1']}; nothing written")
    partial.replace(out / name)
    print(f"verified {name} bytes={size} sha256={sha256.hexdigest()[:16]}", flush=True)
    return {**{key: row[key] for key in ("title", "url", "page", "width", "height", "date_taken", "license", "author", "source", "description")}, "file": name, "bytes": size,
            "sha256": sha256.hexdigest(), "retrieved_at_utc": retrieved}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True, help="telescope the photos show, recorded in the manifest")
    parser.add_argument("--category", required=True, help="Commons category, for example 'Category:James Webb Space Telescope at Northrop Grumman in Redondo Beach, California'")
    parser.add_argument("--title-pattern", required=True, help="regular expression the file title must match")
    parser.add_argument("--start", required=True, help="first original date, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last original date, YYYY-MM-DD")
    parser.add_argument("--licenses", default=os.environ.get("BRIEF_PHOTO_LICENSES", "Public domain,CC BY 2.0,CC BY 4.0"))
    parser.add_argument("--min-pixels", type=int, default=knob("BRIEF_PHOTO_MIN_PIXELS", 20_000_000))
    parser.add_argument("--out", type=Path, required=True, help="empty staging directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Reference photo selection target={args.target} category={args.category!r} pattern={args.title_pattern!r} window={args.start}..{args.end} licences={args.licenses} min_pixels={args.min_pixels}", flush=True)
    rows = category_files(args.category)
    print(f"category files={len(rows)}", flush=True)
    chosen = select(rows, args.title_pattern, args.start, args.end, [name.strip() for name in args.licenses.split(",")], args.min_pixels)
    if not chosen:
        raise SystemExit("no file meets the rule; nothing downloaded")
    records = []
    for index, row in enumerate(chosen):
        if index:
            # the upload servers throttle bursts of originals
            __import__("time").sleep(knob("BRIEF_FETCH_PAUSE_S", 5.0))
        records.append({"target": args.target, **download(row, args.out)})
    duplicates = len(records) - len({record["sha256"] for record in records})
    if duplicates:
        raise SystemExit(f"{duplicates} downloads are byte-identical copies under different titles; refine the rule")
    with (args.out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    rule = {"schema": "brief-reference-photo-selection-v1", "target": args.target, "category": args.category, "title_pattern": args.title_pattern, "start": args.start, "end": args.end,
            "licenses": args.licenses, "min_pixels": args.min_pixels, "category_files": len(rows), "selected": [record["file"] for record in records]}
    (args.out / "selection.json").write_text(json.dumps(rule, indent=2) + "\n")
    print(f"Reference photos staged files={len(records)} bytes={sum(r['bytes'] for r in records)} manifest={args.out / 'manifest.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
