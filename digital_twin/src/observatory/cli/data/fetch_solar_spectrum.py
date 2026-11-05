"""Retain and audit the complete calibrated solar reference spectrum."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, fetch_directory, sha256, utc
from observatory.inputs import fetch


def main(root):
    started = time.perf_counter()
    config = json.loads((study / "config/observatory/solar_sources.json").read_text())["reference_spectrum"]
    directory = fetch_directory(root, "solar") / "hsrs"
    records = []
    for suffix in (".dds", ".das", ".csv"):
        records.append(
            fetch(
                config["endpoint"] + suffix,
                directory / ("tsis1_hsrs" + suffix),
                {"configuration": config, "role": "full source spectrum or original provider metadata"},
            )
        )
    path = directory / "tsis1_hsrs.csv"
    with path.open() as stream:
        columns = stream.readline().strip().split(",")
        if columns != config["columns"]:
            raise ValueError(f"solar source columns differ: {columns}")
        values = np.loadtxt(stream, delimiter=",")
    if values.ndim != 2 or values.shape[1] != len(columns) or not np.isfinite(values).all():
        raise ValueError("solar spectrum has missing or malformed values")
    wavelength, irradiance, uncertainty = values.T
    if np.any(np.diff(wavelength) <= 0) or np.any(irradiance < 0) or np.any(uncertainty < 0):
        raise ValueError("solar spectrum has duplicate/unordered wavelengths or negative physical fields")
    integrated = float(np.trapz(irradiance, wavelength))
    uncertainty_bound = float(np.trapz(uncertainty, wavelength))
    manifest = {
        "status": "complete",
        "configuration": config,
        "records": records,
        "rows": len(values),
        "columns": columns,
        "wavelength_range_nm": [float(wavelength[0]), float(wavelength[-1])],
        "native_spacing_range_nm": [float(np.diff(wavelength).min()), float(np.diff(wavelength).max())],
        "irradiance_range_w_m2_nm": [float(irradiance.min()), float(irradiance.max())],
        "integrated_over_source_range_w_m2": integrated,
        "fully_correlated_integrated_uncertainty_bound_w_m2": uncertainty_bound,
        "cleaning": "none; retain complete source grid, spectrum and uncertainty",
        "missing_values": 0,
        "duplicate_wavelengths": 0,
        "negative_values": 0,
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "implementation_sha256": sha256(__file__),
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
        "scope": "calibrated reference source; renderer radiometry, apparent solar variability and ocean material conversion require separate validation",
    }
    atomic_json(directory / "manifest.json", manifest)
    print(
        f"Solar reference audited rows={len(values)} wavelength_range_nm={manifest['wavelength_range_nm']} integrated_w_m2={integrated} elapsed_s={manifest['elapsed_s']} manifest={directory / 'manifest.json'}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    main(parser.parse_args().attempt)
