"""Retain Gaia's complete sampled-spectrum bulk archive with resumable file manifests."""

import argparse
import shutil
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, fetch_directory, knob, sha256
from observatory.inputs import fetch


def main(attempt, stage):
    root = fetch_directory(attempt, "sky") / "spectra_bulk"
    prefix = "Gaia/gdr3/Spectroscopy/xp_sampled_mean_spectrum/"
    url = "https://gaia.eu-1.cdn77-storage.com/?prefix=" + prefix + "&delimiter=/"
    files = []
    pages = []
    marker = None
    while True:
        path = root / f"listing_{len(pages):03d}.xml"
        record = fetch(url + ("&marker=" + quote(marker, safe="") if marker else ""), path, {"source": "https://cdn.gea.esac.esa.int/?prefix=" + prefix})
        pages.append(record)
        tree = ET.parse(path).getroot()
        for entry in tree.findall("{*}Contents"):
            key = entry.findtext("{*}Key")
            if not key.startswith(prefix) or Path(key).name in (".", ".."):
                raise ValueError("unexpected archive object key")
            files.append(
                {"key": key, "bytes": int(entry.findtext("{*}Size")), "modified": entry.findtext("{*}LastModified"), "etag": entry.findtext("{*}ETag")}
            )
        if tree.findtext("{*}IsTruncated") == "false":
            break
        next_marker = tree.findtext("{*}NextMarker")
        if not next_marker or next_marker == marker:
            raise ValueError("archive listing pagination stalled")
        marker = next_marker
    if len({row["key"] for row in files}) != len(files):
        raise ValueError("duplicate archive keys")
    total = sum(row["bytes"] for row in files)
    remaining = sum(row["bytes"] for row in files if not (root / "files" / Path(row["key"]).name).exists())
    free = shutil.disk_usage(root).free
    reserve = knob("OBS_SPECTRA_FREE_RESERVE_BYTES", 100000000000)
    if free < remaining + reserve:
        raise RuntimeError(f"archive storage insufficient free={free} remaining={remaining} reserve={reserve}")
    atomic_json(
        root / "inventory.json",
        {
            "pages": pages,
            "files": files,
            "total_bytes": total,
            "source": "https://www.cosmos.esa.int/web/gaia-users/archive/extract-data",
            "selection": "complete published xp_sampled_mean_spectrum archive; render selection applied only to derived outputs",
        },
    )
    print(f"Bulk inventory ready files={len(files)} bytes={total} remaining_bytes={remaining} free_bytes={free} path={root}/inventory.json", flush=True)
    if stage == "index":
        return
    selected = files[: knob("OBS_BULK_PROBE_FILES", 3)] if stage == "probe" else files

    def download(item):
        started = time.perf_counter()
        path = root / "files" / Path(item["key"]).name
        record = fetch("https://cdn.gea.esac.esa.int/" + item["key"], path, {"archive_modified": item["modified"], "archive_etag": item["etag"]})
        if record["bytes"] != item["bytes"]:
            raise ValueError(f"archive object size mismatch: {path}")
        result = {"path": str(path), "bytes": record["bytes"], "sha256": record["sha256"], "elapsed_s": time.perf_counter() - started}
        print(f"Bulk object validated bytes={record['bytes']} elapsed_s={result['elapsed_s']} path={path}", flush=True)
        return result

    records = []
    with ThreadPoolExecutor(max_workers=knob("OBS_SPECTRA_BULK_WORKERS", 3)) as pool:
        for result in pool.map(download, selected):
            records.append(result)
            atomic_json(
                root / "progress.json",
                {"completed_files": len(records), "expected_files": len(selected), "bytes": sum(row["bytes"] for row in records), "latest": result},
            )
    atomic_json(
        root / (stage + "_audit.json"),
        {
            "complete_archive": stage == "all" and len(records) == len(files),
            "files": records,
            "inventory_sha256": sha256(root / "inventory.json"),
            "bytes": sum(row["bytes"] for row in records),
        },
    )
    print(f"Bulk retrieval complete stage={stage} files={len(records)} path={root}/{stage}_audit.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--stage", choices=["index", "probe", "all"], default="all")
    args = parser.parse_args()
    main(args.attempt, args.stage)
