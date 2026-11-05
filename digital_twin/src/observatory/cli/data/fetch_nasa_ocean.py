"""Acquire and audit complete NASA ocean and wind files selected by retained CMR metadata."""

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

import netCDF4
import numpy as np
from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, fetch_directory, knob, sha256, utc
from observatory.earthdata import fetch_authenticated


def plain(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, bytes):
        return value.decode()
    return value


def audit(path, source):
    result = {
        "source_sha256": source["sha256"],
        "cleaning": "none; preserve source bytes, fill values, quality metadata and negative retrievals",
        "variables": {},
    }
    with netCDF4.Dataset(path) as dataset:
        result["dimensions"] = {key: len(value) for key, value in dataset.dimensions.items()}
        result["attributes"] = {key: plain(dataset.getncattr(key)) for key in dataset.ncattrs()}
        for name, field in dataset.variables.items():
            attrs = {key: plain(field.getncattr(key)) for key in field.ncattrs()}
            row = {"dimensions": list(field.dimensions), "shape": list(field.shape), "dtype": str(field.dtype), "attributes": attrs}
            if not np.issubdtype(field.dtype, np.number):
                result["variables"][name] = row
                continue
            field.set_auto_maskandscale(False)
            total = valid = negative = outside = 0
            low = high = None
            sum_value = 0.0
            sum_square = 0.0
            blocks = range(0, field.shape[0], knob("OBS_NASA_AUDIT_BLOCK_ROWS", 128)) if field.ndim else [0]
            for start in blocks:
                raw = np.asarray(field[start : start + knob("OBS_NASA_AUDIT_BLOCK_ROWS", 128)] if field.ndim else field[...])
                mask = ~np.isfinite(raw)
                for marker in ("_FillValue", "missing_value"):
                    if marker in attrs:
                        mask |= np.isin(raw, np.atleast_1d(attrs[marker]))
                bounds = attrs.get("valid_range", [attrs.get("valid_min"), attrs.get("valid_max")])
                invalid_range = np.zeros(raw.shape, dtype=bool)
                if bounds[0] is not None:
                    invalid_range |= raw < bounds[0]
                if bounds[1] is not None:
                    invalid_range |= raw > bounds[1]
                outside += int(np.count_nonzero(invalid_range & ~mask))
                data = np.asarray(raw, dtype=np.float64) * attrs.get("scale_factor", 1.0) + attrs.get("add_offset", 0.0)
                mask |= ~np.isfinite(data)
                good = data[~mask]
                total += data.size
                valid += good.size
                negative += int(np.count_nonzero(good < 0))
                if good.size:
                    low = float(good.min()) if low is None else min(low, float(good.min()))
                    high = float(good.max()) if high is None else max(high, float(good.max()))
                    sum_value += float(good.sum())
                    sum_square += float(np.dot(good, good))
            row.update(
                samples=int(total),
                valid=int(valid),
                missing=int(total - valid),
                negative=negative,
                outside_declared_range=outside,
                minimum=low,
                maximum=high,
                mean=sum_value / valid if valid else None,
                rms=float(np.sqrt(sum_square / valid)) if valid else None,
            )
            if field.ndim == 1:
                coordinate = np.asarray(field[:], dtype=np.float64) * attrs.get("scale_factor", 1.0) + attrs.get("add_offset", 0.0)
                row.update(
                    duplicate_coordinates=int(len(coordinate) - len(np.unique(coordinate))),
                    strictly_increasing=bool(np.all(np.diff(coordinate) > 0)),
                    strictly_decreasing=bool(np.all(np.diff(coordinate) < 0)),
                )
                if name == "time":
                    row["utc_coordinates"] = [value.isoformat() for value in netCDF4.num2date(coordinate, field.units, getattr(field, "calendar", "standard"))]
            result["variables"][name] = row
            print(
                f"NASA source audit path={path.name} variable={name} shape={field.shape} valid={valid} missing={total - valid} negative={negative}", flush=True
            )
    return result


def main(args):
    started = time.perf_counter()
    selected = {}
    sources = []
    for path in args.metadata:
        entries = json.loads(path.read_text())["feed"]["entry"]
        sources.append({"path": str(path), "sha256": sha256(path), "raw_granules": len(entries)})
        for row in entries:
            for link in row.get("links", []):
                url = link["href"]
                parsed = urlsplit(url)
                if not link.get("rel", "").endswith("data#") or not parsed.path.endswith((".nc", ".nc4")):
                    continue
                item = selected.setdefault(
                    url, {"collection": row["collection_concept_id"], "granules": [], "start": row["time_start"], "end": row["time_end"]}
                )
                if (item["collection"], item["start"], item["end"]) != (row["collection_concept_id"], row["time_start"], row["time_end"]):
                    raise ValueError("duplicate NASA data URL has inconsistent collection or temporal identity")
                item["granules"].append(row["id"])
    if not selected:
        raise ValueError("CMR metadata selected no complete NetCDF files")
    destination = fetch_directory(args.attempt, "ocean") / "nasa"
    destination.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    receipt = destination / "selections" / identity
    receipt.mkdir(parents=True, exist_ok=True)
    records = []
    base = {
        "metadata": sources,
        "selection": "all unique complete NetCDF data URLs in the retained CMR responses; preserve every granule alias",
        "unique_files": len(selected),
        "implementation_sha256": sha256(__file__),
        "transport_sha256": sha256(study / "src/observatory/earthdata.py"),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "netcdf_version": netCDF4.__version__,
        "started_at": utc(),
        "scope": "source acquisition and full numeric-variable audit; no wind-driven BRDF or native renderer acceptance",
    }
    print(f"NASA acquisition start unique_files={len(selected)} job={base['job_id']} manifest={receipt}/manifest.json", flush=True)
    for url, metadata in tqdm(sorted(selected.items()), desc="NASA source files"):
        path = destination / metadata["collection"] / Path(urlsplit(url).path).name
        source = fetch_authenticated(url, path, metadata)
        audit_path = path.with_name(path.name + ".audit.json")
        if audit_path.exists():
            report = json.loads(audit_path.read_text())
            if report.get("source_sha256") != source["sha256"] or report.get("audit_implementation_sha256") != base["implementation_sha256"]:
                raise RuntimeError(f"NASA audit cache identity mismatch: {audit_path}")
            print(f"NASA audit hit path={audit_path} retrieved_at={source['retrieved_at']} age_s={time.time() - audit_path.stat().st_mtime:.1f}", flush=True)
        else:
            report = audit(path, source)
            report["audit_implementation_sha256"] = base["implementation_sha256"]
            atomic_json(audit_path, report)
        records.append({"source": source, "audit": str(audit_path), "audit_sha256": sha256(audit_path)})
        atomic_json(
            receipt / "manifest.json",
            {
                **base,
                "status": "complete" if len(records) == len(selected) else "in progress",
                "records": records,
                "updated_at": utc(),
                "elapsed_s": time.perf_counter() - started,
            },
        )
    rows = [
        {"path": record["source"]["path"], "sha256": record["source"]["sha256"], "bytes": record["source"]["bytes"], "url": record["source"]["url"]}
        for record in records
    ]
    temporary = receipt / "files.csv.part"
    with temporary.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(receipt / "files.csv")
    print(
        f"NASA acquisition complete files={len(records)} bytes={sum(row['bytes'] for row in rows)} elapsed_s={time.perf_counter() - started:.3f} manifest={receipt}/manifest.json",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("metadata", nargs="+", type=Path)
    main(parser.parse_args())
