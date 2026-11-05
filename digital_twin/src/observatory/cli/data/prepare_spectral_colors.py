"""Integrate retained Gaia spectra while auditing selection and source checksums."""

import argparse
import csv
import gzip
import hashlib
import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.colorimetry import Colorimetry
from observatory.common import atomic_json, input_directory, knob, sha256
from observatory.inputs import fetch


def main(attempt, watch):
    root = input_directory(attempt, "sky") / "spectra_bulk"
    inventory = json.loads((root / "inventory.json").read_text())
    checksum_path = root / "files/_MD5SUM.txt"
    fetch("https://cdn.gea.esac.esa.int/Gaia/gdr3/Spectroscopy/xp_sampled_mean_spectrum/_MD5SUM.txt", checksum_path)
    checksums = {Path(row.split()[-1].lstrip("*")).name: row.split()[0] for row in checksum_path.read_text().splitlines() if row.strip()}
    selection = input_directory(attempt, "sky") / "spectra/index.json"
    index = json.loads(selection.read_text())
    ids = set()
    for record in index["raw_tiles"]:
        with Path(record["path"]).open() as f:
            ids.update(int(row["source_id"]) for row in csv.DictReader(f))
    if len(ids) != index["rows"]:
        raise ValueError("source selection index has different cardinality")
    model = Colorimetry(attempt)
    grid = model.config["spectral_grid_nm"]
    sampling = np.arange(grid["first"], grid["last"] + grid["step"], grid["step"], dtype=np.float64)
    identity = {
        "selection_sha256": sha256(selection),
        "radiometry_sha256": sha256(study / "config/observatory/radiometry.json"),
        "cie_sha256": sha256(model.source),
        "implementation_sha256": sha256(Path(__file__)),
        "integrator_sha256": sha256(study / "src/observatory/colorimetry.py"),
        "numpy": np.__version__,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = attempt / "outputs/sky/spectral_colors" / key
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "identity.json", identity)
    files = [Path(row["key"]).name for row in inventory["files"] if row["key"].endswith(".csv.gz")]

    def process(name):
        started = time.perf_counter()
        path = root / "files" / name
        source = json.loads(path.with_name(path.name + ".source.json").read_text())
        destination = output / (name.removesuffix(".csv.gz") + ".csv")
        audit = destination.with_suffix(".audit.json")
        if audit.exists() and destination.exists():
            record = json.loads(audit.read_text())
            if record["source_sha256"] == source["sha256"] and sha256(destination) == record["output_sha256"] and sha256(path) == source["sha256"]:
                print(f"Spectral colour cache hit path={destination} age_s={time.time() - destination.stat().st_mtime}", flush=True)
                return record
            raise ValueError(f"derived spectral cache identity mismatch: {path}")
        digest = hashlib.md5()
        digest_sha = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(knob("OBS_HASH_BLOCK_BYTES", 1048576)), b""):
                digest.update(block)
                digest_sha.update(block)
        if digest.hexdigest() != checksums[name] or digest_sha.hexdigest() != source["sha256"]:
            raise ValueError(f"spectrum source checksum mismatch: {path}")
        selected = []
        flux = []
        error = []
        raw_rows = 0
        with gzip.open(path, "rt") as f:
            rows = csv.DictReader(line for line in f if not line.startswith("#"))
            for row in rows:
                raw_rows += 1
                source_id = int(row["source_id"])
                if source_id in ids:
                    selected.append(source_id)
                    flux.append(np.fromstring(row["flux"].strip("[]"), sep=","))
                    error.append(np.fromstring(row["flux_error"].strip("[]"), sep=","))
        if len(set(selected)) != len(selected):
            raise ValueError(f"duplicate source in {path}")
        flux = np.asarray(flux, dtype=np.float64).reshape(-1, len(sampling))
        error = np.asarray(error, dtype=np.float64).reshape(flux.shape)
        xyz, bound = model.integrate(flux, error, sampling)
        rgb, flags = model.display_rgb(xyz)
        tmp = destination.with_suffix(".tmp")
        with tmp.open("w") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "source_id",
                    "x_lux",
                    "y_lux",
                    "z_lux",
                    "x_error_upper_lux",
                    "y_error_upper_lux",
                    "z_error_upper_lux",
                    "r_lux",
                    "g_lux",
                    "b_lux",
                    "out_of_gamut",
                    "invalid_photopic_flux",
                ]
            )
            for i, source_id in enumerate(selected):
                writer.writerow([source_id, *xyz[i], *bound[i], *rgb[i], bool(flags["out_of_gamut"][i]), bool(flags["invalid_photopic_flux"][i])])
        tmp.replace(destination)
        record = {
            "source_path": str(path),
            "source_sha256": source["sha256"],
            "published_md5": checksums[name],
            "raw_rows": raw_rows,
            "selected_rows": len(selected),
            "output_path": str(destination),
            "output_sha256": sha256(destination),
            "negative_flux_samples": int(np.count_nonzero(flux < 0)),
            "total_flux_samples": flux.size,
            "out_of_gamut_sources": int(flags["out_of_gamut"].sum()),
            "invalid_photopic_sources": int(flags["invalid_photopic_flux"].sum()),
            "elapsed_s": time.perf_counter() - started,
        }
        atomic_json(audit, record)
        print(f"Spectral colours ready raw_rows={raw_rows} selected_rows={len(selected)} elapsed_s={record['elapsed_s']} path={destination}", flush=True)
        return record

    records = []
    scheduled = set()
    pending = {}
    last = time.monotonic()
    workers = knob("OBS_SPECTRAL_PROCESS_WORKERS", 3)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while len(scheduled) < len(files) or pending:
            for name in files:
                path = root / "files" / name
                if name not in scheduled and path.is_file() and path.with_name(path.name + ".source.json").is_file() and len(pending) < workers:
                    pending[pool.submit(process, name)] = name
                    scheduled.add(name)
            if not pending and not watch:
                break
            completed, _ = wait(pending, timeout=knob("OBS_SPECTRAL_PROCESS_POLL_S", 2.0), return_when=FIRST_COMPLETED) if pending else (set(), set())
            if not pending:
                time.sleep(knob("OBS_SPECTRAL_PROCESS_POLL_S", 2.0))
            for future in completed:
                records.append(future.result())
                del pending[future]
                atomic_json(
                    output / "progress.json",
                    {
                        "completed_files": len(records),
                        "expected_files": len(files),
                        "selected_rows": sum(row["selected_rows"] for row in records),
                        "raw_rows": sum(row["raw_rows"] for row in records),
                        "latest": records[-1],
                    },
                )
            if time.monotonic() - last >= knob("OBS_SPECTRAL_PROCESS_HEARTBEAT_S", 20.0):
                download = root / "progress.json"
                print(
                    f"Spectral preparation heartbeat completed_files={len(records)} expected_files={len(files)} active_files={list(pending.values())} download_heartbeat_age_s={time.time() - download.stat().st_mtime if download.exists() else None}",
                    flush=True,
                )
                last = time.monotonic()
    count = sum(row["selected_rows"] for row in records)
    complete = len(records) == len(files)
    if complete and count != len(ids):
        raise ValueError(f"spectral source coverage mismatch detected={count} expected={len(ids)}")
    atomic_json(
        output / "manifest.json",
        {
            "identity": identity,
            "key": key,
            "complete_archive_processed": complete,
            "selected_rows": count,
            "expected_selected_rows": len(ids),
            "files": records,
            "flux_unit": "lux; tristimulus equivalent irradiance at the catalog observer",
            "gamut_policy": "preserve XYZ; display-only nonnegative Rec.709 mapping preserves photopic Y",
            "wavelength_convention": "Gaia absolute nanometres; CIE standard-air response; convention sensitivity remains a validation requirement",
        },
    )
    atomic_json(attempt / "outputs/sky/spectral_colors/latest.json", {"directory": str(output), "key": key, "complete": complete})
    print(f"Spectral preparation complete files={len(records)} selected_rows={count} complete={complete} path={output}/manifest.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    main(args.attempt, args.watch)
