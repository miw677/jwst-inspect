"""Retain complete NAIF planet-center kernels with published checksums and coverage."""

import argparse
import hashlib
import json
from pathlib import Path

import spiceypy as spice
from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, kernel_directory, knob
from observatory.inputs import fetch, shared_record


def main(root):
    config = json.loads((study / "config/observatory/planet_centers.json").read_text())
    directory = kernel_directory(root, json.loads((study / "config/observatory/observatory.json").read_text()))
    records_dir = root / "inputs/kernels"
    # a shared raw dataset is verified against its own manifest and never written to; the attempt keeps the records
    retain = fetch if directory == records_dir else shared_record
    catalog = directory / "satellite_summaries.txt"
    checksums = directory / "satellite_checksums.txt"
    retain(config["catalog"], catalog)
    retain(config["checksum_catalog"], checksums)
    declared = {row.split()[-1].lstrip("*"): row.split()[0] for row in checksums.read_text().splitlines() if row.strip()}
    prefix = config["catalog"].rsplit("/", 1)[0] + "/"
    records = []
    for item in tqdm(config["sources"], desc="Planet-center reference kernels"):
        name = item["filename"]
        path = directory / name
        record = retain(
            prefix + name,
            path,
            {
                "license": "NASA NAIF public ancillary data; source kernel comments retained",
                "role": "physical center relative to satellite-system barycenter",
                "body": item["body"],
            },
        )
        comments = path.with_suffix(".cmt")
        retain(prefix + comments.name, comments)
        if name not in declared:
            raise ValueError(f"no published checksum for {name}")
        digest = hashlib.md5()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(knob("OBS_HASH_BLOCK_BYTES", 1048576)), b""):
                digest.update(block)
        if digest.hexdigest() != declared[name]:
            raise ValueError(f"published checksum mismatch: {name}")
        bodies = list(map(int, spice.spkobj(str(path))))
        coverage = {}
        for body in bodies:
            window = spice.spkcov(str(path), body)
            coverage[str(body)] = [list(spice.wnfetd(window, i)) for i in range(spice.wncard(window))]
        records.append(
            {
                "body": item["body"],
                "source": record,
                "published_md5": digest.hexdigest(),
                "kernel_bodies": bodies,
                "coverage_et_tdb_s": coverage,
                "comments": str(comments),
            }
        )
        atomic_json(records_dir / "planet_centers_manifest.json", {"config": config, "records": records, "complete": len(records) == len(config["sources"])})
        print(
            f"Planet-center kernel verified body={item['body']} bytes={path.stat().st_size} bodies={len(bodies)} manifest={records_dir}/planet_centers_manifest.json",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    main(parser.parse_args().attempt)
