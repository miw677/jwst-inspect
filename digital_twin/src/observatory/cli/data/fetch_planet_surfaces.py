"""Retain the global surface mosaics named in config/observatory/planet_surfaces.json, check their georeference and coverage on the device, and optionally stage them as an administrator intake for /data/shared/raw/observatory_inputs/surfaces."""

import argparse
import csv
import os
import shutil
import time
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from observatory import planet_surface
from observatory.common import atomic_json, fetch_directory, sha256, utc
from observatory.inputs import fetch

RAW_DATASET = "observatory_inputs"
RAW_SUBJECT = "observatory_inputs/surfaces"


def stage_intake(intake, records, config_path):
    """Write the files, provenance record, manifest rows and install script an administrator reviews and runs to land the mosaics in /data/shared/raw."""
    intake.mkdir(parents=True, exist_ok=True)
    stamp = intake.name
    rows, details, licences = [], {}, {}
    for body, (path, record, entry) in records.items():
        relpath = f"{RAW_SUBJECT}/{entry['raw_relpath']}"
        staged = intake / "files" / relpath
        staged.parent.mkdir(parents=True, exist_ok=True)
        if not staged.exists():
            print(f"[INTAKE stage] body={body} copy {path} -> {staged}", flush=True)
            shutil.copyfile(path, staged)
        if sha256(staged) != record["sha256"]:
            raise ValueError(f"staged copy {staged} differs from the retrieved bytes")
        rows.append({"dataset": RAW_DATASET, "relpath": relpath, "bytes": record["bytes"], "sha256": record["sha256"], "source_url": record["url"], "retrieved_at_utc": record["retrieved_at"]})
        details[relpath] = {"bytes": record["bytes"], "sha256": record["sha256"], "source_url": record["url"], "retrieved_at_utc": record["retrieved_at"], "headers": record.get("request_headers", {})}
        licences[relpath] = {"usage_terms": entry["license"], "product": entry["product"], "role": f"{body} base colour, {entry['selection']}"}
    record_name = f"{RAW_DATASET}_surfaces_{stamp}_record.json"
    provenance = {
        "schema": "dt-raw-intake-record-v1",
        "dataset": RAW_DATASET,
        "files": sorted(details),
        "file_details": details,
        "sources": [f"python -m observatory.data fetch planet_surfaces, config/observatory/planet_surfaces.json (sha256 {sha256(config_path)})"],
        "licences": licences,
        "note": "Global surface mosaics for the observatory planet globes; each is retained verbatim and audited for georeference and coverage before staging.",
    }
    atomic_json(intake / "files" / "provenance" / record_name, provenance)
    with (intake / "raw_manifest_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "relpath", "bytes", "sha256", "source_url", "retrieved_at_utc"])
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "#!/bin/bash",
        f"# Install intake {stamp} into /data/shared/raw and append its manifest rows (administrator). Review, then run: sudo bash {intake}/install_raw.sh",
        "set -euo pipefail",
        f'jwst-raw-lock unlock --reason "Observatory v6: land the planet surface mosaics of intake {stamp}"',
    ]
    for relpath in [*sorted(details), f"provenance/{record_name}"]:
        source = intake / "files" / relpath
        lines += [f'test ! -e "/data/shared/raw/{relpath}"', f'install -D -m 0444 "{source}" "/data/shared/raw/{relpath}"']
    lines += [
        f'tail -n +2 "{intake}/raw_manifest_rows.csv" >> "/data/shared/raw/manifest.csv"',
        f'printf "%s,%s,%s,%s,%s,%s\\n" "{RAW_DATASET}" "provenance/{record_name}" "$(stat -c %s "{intake}/files/provenance/{record_name}")" "$(sha256sum "{intake}/files/provenance/{record_name}" | cut -d" " -f1)" "local-acquisition-record-of:{rows[0]["source_url"]}" "{rows[0]["retrieved_at_utc"]}" >> "/data/shared/raw/manifest.csv"',
        *[f'chmod -R a-w "/data/shared/raw/{Path(relpath).parent}"' for relpath in sorted(details)],
        "jwst-raw-lock lock --baseline",
        "jwst-raw-lock verify --quick",
    ]
    (intake / "install_raw.sh").write_text("\n".join(lines) + "\n")
    atomic_json(intake / "intake.json", {"schema": "dt-raw-intake-v2", "intake": str(intake), "sources_list": str(config_path), "sources_sha256": sha256(config_path), "files": [{**row, "raw_relpath": row["relpath"]} for row in rows]})
    print(f"[INTAKE ready] {intake} files={len(rows)} review then: sudo bash {intake}/install_raw.sh", flush=True)


def main(root, intake=None):
    started = time.perf_counter()
    config_path = study / "config/observatory/planet_surfaces.json"
    entries = planet_surface.config(study)["bodies"]
    directory = fetch_directory(root, "surfaces")
    out = root / "outputs/planet_surfaces"
    out.mkdir(parents=True, exist_ok=True)
    retained, results = {}, {}
    for body, entry in entries.items():
        target = directory / entry["raw_relpath"]
        print(f"[PLANET SURFACE before] body={body} url={entry['url']} target={target} retrieved_at_utc={utc()}", flush=True)
        record = fetch(entry["url"], target, {"role": f"{body} global surface mosaic", "product": entry["product"], "license": entry["license"]})
        if entry["sha256"] != "pending first retrieval" and record["sha256"] != entry["sha256"]:
            raise ValueError(f"{body}: retrieved bytes {record['sha256']} differ from the pin {entry['sha256']}")
        geo = planet_surface.frame(target, entry["sphere_radius_m"])
        extent = planet_surface.check_global(geo)
        band = planet_surface.read_band(target, geo)
        coverage = planet_surface.audit(band, geo["nodata"])
        verdict = planet_surface.check_coverage(coverage)
        results[body] = {"record": record, "frame": geo, "extent": extent, "coverage": coverage, "coverage_verdict": verdict}
        print(f"[PLANET SURFACE after] body={body} raster={geo['width']}x{geo['height']} extent={geo['extent_deg']} nodata={coverage['nodata_fraction']:.6f} caps={coverage['north_cap_nodata_fraction']:.6f}/{coverage['south_cap_nodata_fraction']:.6f} dn={coverage['valid_min']}..{coverage['valid_max']} mean={coverage['valid_mean']:.2f} passed={verdict['passed']}", flush=True)
        if not verdict["passed"]:
            atomic_json(out / "audit.json", {"schema": "observatory-planet-surfaces-audit-v1", "bodies": results, "created_at": utc()})
            raise SystemExit(f"{body}: coverage audit refused the mosaic: {verdict['failures']}")
        retained[body] = (target, record, entry)
    manifest = {
        "schema": "observatory-planet-surfaces-audit-v1",
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "bodies": results,
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "implementation_sha256": sha256(__file__),
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
    }
    atomic_json(out / "audit.json", manifest)
    print(f"[PLANET SURFACES] audit={out / 'audit.json'} bodies={list(results)} elapsed_s={manifest['elapsed_s']:.1f}", flush=True)
    if intake is not None:
        stage_intake(intake, retained, config_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--intake", type=Path, help="stage the audited mosaics as an administrator intake for /data/shared/raw at this directory")
    args = parser.parse_args()
    main(args.attempt, args.intake)
