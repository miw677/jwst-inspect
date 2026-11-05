"""Retain full-response solar photometry of the reference spectrum, the product the scene sunlight, the solar disc and the ocean material read from outputs/solar/photometry."""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

from observatory.layout import package_root

study = package_root()
from observatory.colorimetry import Colorimetry
from observatory.common import atomic_json, input_directory, knob, sha256, utc
from observatory.spectral_response import product_integral, response_grid, vacuum_to_air


def main(root):
    started = time.perf_counter()
    directory = input_directory(root, "solar") / "hsrs"
    manifest = json.loads((directory / "manifest.json").read_text())
    source = next(row for row in manifest["records"] if row["path"].endswith(".csv"))
    # the manifest may name the attempt that fetched the spectrum; this attempt's copy is the one integrated
    path = directory / Path(source["path"]).name
    if sha256(path) != source["sha256"]:
        raise ValueError(f"solar reference source changed: {path}")
    source = {**source, "path": str(path)}
    print(f"Solar photometry start source={path} rows_expected={manifest.get('rows')}", flush=True)
    values = np.loadtxt(path, delimiter=",", skiprows=1)
    wavelength, irradiance, uncertainty = values.T
    model = Colorimetry(root)
    convention_path = study / "config/observatory/spectral_conventions.json"
    configuration = json.loads(convention_path.read_text())
    period = knob("OBS_OCEAN_REFERENCE_PERIOD", "2025-09")
    ocean = json.loads((input_directory(root, "ocean") / "cci_v6" / period / "metadata.json").read_text())
    rows = ocean["table"]["rows"]
    bands = sorted({float(row[4]) for row in rows if row[0] == "attribute" and row[1].startswith("Rrs_") and row[2] == "wavelength"})
    grid, observer = response_grid(wavelength, model.wavelength, configuration, bands)
    cmf = np.column_stack([np.interp(grid, observer, model.cmf[:, i]) for i in range(model.cmf.shape[1])])
    flux = np.interp(grid, wavelength, irradiance)
    error = np.interp(grid, wavelength, uncertainty)
    peak = model.config["photopic_peak_lm_w"]
    xyz = peak * product_integral(grid, flux, cmf)
    bound = peak * product_integral(grid, error, cmf)
    covered = (grid >= bands[0]) & (grid <= bands[-1])
    fraction = peak * product_integral(grid[covered], flux[covered], cmf[covered]) / xyz
    np.testing.assert_allclose(vacuum_to_air(observer, configuration), model.wavelength, rtol=0, atol=knob("OBS_SPECTRAL_WAVELENGTH_TEST_TOL_NM", 1e-8))
    # an independent Simpson quadrature over each interval checks the product integral
    middle = (grid[:-1] + grid[1:]) / 2
    mid_flux = np.interp(middle, wavelength, irradiance)
    mid_cmf = np.column_stack([np.interp(middle, observer, model.cmf[:, i]) for i in range(model.cmf.shape[1])])
    samples = np.stack((flux[:-1, None] * cmf[:-1], mid_flux[:, None] * mid_cmf, flux[1:, None] * cmf[1:]))
    independent = peak * np.sum(np.diff(grid)[:, None] * simpson(samples, x=np.array([0.0, 0.5, 1.0]), axis=0), axis=0)
    np.testing.assert_allclose(xyz, independent, rtol=knob("OBS_SPECTRAL_QUADRATURE_REL_TOL", 1e-12), atol=0)
    rgb, flags = model.display_rgb(xyz)
    raw_rgb = xyz @ model.xyz_to_rgb.T
    if np.any(flags["out_of_gamut"]):
        raise ValueError("reference sunlight requires unsupported gamut mapping")
    out = root / "outputs/validation/solar_spectrum" / uuid.uuid4().hex
    out.mkdir(parents=True)
    table = out / "native_observer_response.csv"
    temporary = table.with_suffix(".tmp")
    np.savetxt(
        temporary,
        np.column_stack((grid, flux, error, cmf)),
        delimiter=",",
        header="vacuum_wavelength_nm,irradiance_w_m2_nm,uncertainty_w_m2_nm,xbar,ybar,zbar",
        comments="",
    )
    temporary.replace(table)
    result = {
        "status": "passed",
        "source": source,
        "source_rows": len(values),
        "integration_rows": len(grid),
        "xyz_lux": xyz.tolist(),
        "fully_correlated_xyz_uncertainty_bound_lux": bound.tolist(),
        "linear_rec709_lux": raw_rgb.tolist(),
        "luminance_normalized_rec709": (rgb / xyz[1]).tolist(),
        "ocean_nominal_band_range_nm": [bands[0], bands[-1]],
        "ocean_reference_period": period,
        "ocean_band_range_fraction_of_solar_xyz": fraction.tolist(),
        "cie_sha256": sha256(model.source),
        "convention_sha256": sha256(convention_path),
        "implementation_sha256": sha256(study / "src/observatory/spectral_response.py"),
        "recipe_sha256": sha256(__file__),
        "native_response": {"path": str(table), "sha256": sha256(table)},
        "checks": [
            "complete source checksum",
            "full native sampling and complete observer wavelength range",
            "standard-air round trip",
            "independent Simpson product quadrature",
        ],
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
        "scope": "reference-spectrum photometry and numerical checks; ocean spectral interpolation, bidirectional response, atmospheric transfer and native light revalidation remain separate",
    }
    atomic_json(out / "result.json", result)
    atomic_json(root / "outputs/solar/photometry/latest.json", {"path": str(out / "result.json"), "sha256": sha256(out / "result.json")})
    print(
        f"Solar photometry passed illuminance_lux={xyz[1]} ocean_range_response_fraction={fraction.tolist()} source_rows={len(values)} integration_rows={len(grid)} elapsed_s={result['elapsed_s']:.2f} evidence={out / 'result.json'}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    main(parser.parse_args().attempt)
