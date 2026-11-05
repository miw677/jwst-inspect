"""Convert measured ocean bands into a source-linked RGB reflectance approximation."""

import json
from pathlib import Path

import numpy as np

from .colorimetry import Colorimetry
from .common import input_directory, knob, sha256
from .layout import package_root
from .spectral_response import product_integral, response_grid


def band_basis(wavelength, bands, tails):
    wavelength = np.asarray(wavelength)
    bands = np.asarray(bands)
    basis = np.stack([np.interp(wavelength, bands, row) for row in np.eye(len(bands))], axis=-1)
    if tails == "zero":
        basis[(wavelength < bands[0]) | (wavelength > bands[-1])] = 0
    elif tails != "endpoint_hold":
        raise ValueError(f"unsupported ocean spectral extension: {tails}")
    return basis


def solar_weights(root, bands):
    root = Path(root)
    model = Colorimetry(root)
    study = package_root()
    source_path = input_directory(root, "solar") / "hsrs/manifest.json"
    manifest = json.loads(source_path.read_text())
    source = next(row for row in manifest["records"] if row["path"].endswith(".csv"))
    if sha256(source["path"]) != source["sha256"]:
        raise ValueError("solar spectrum checksum changed")
    native = np.loadtxt(source["path"], delimiter=",", skiprows=1)
    convention_path = study / "config/observatory/spectral_conventions.json"
    convention = json.loads(convention_path.read_text())
    grid, observer = response_grid(native[:, 0], model.wavelength, convention, bands)
    mid = (grid[:-1] + grid[1:]) / 2
    points = np.stack((grid[:-1], mid, grid[1:]))
    flux = np.interp(points, native[:, 0], native[:, 1])
    cmf = np.stack([np.interp(points, observer, model.cmf[:, i]) for i in range(model.cmf.shape[1])], axis=-1)
    basis = band_basis(points, bands, "endpoint_hold")
    products = flux[..., None, None] * cmf[..., None, :] * basis[..., None]
    intervals = np.diff(grid)[:, None, None] * (products[0] + 4 * products[1] + products[2]) / 6
    peak = model.config["photopic_peak_lm_w"]
    weights = peak * intervals.sum(axis=0)
    # A whole interval is either inside or outside the measured-band span.
    covered = (mid >= bands[0]) & (mid <= bands[-1])
    limited = peak * intervals[covered].sum(axis=0)
    endpoint_flux = np.interp(grid, native[:, 0], native[:, 1])
    endpoint_cmf = np.stack([np.interp(grid, observer, model.cmf[:, i]) for i in range(model.cmf.shape[1])], axis=-1)
    solar_xyz = peak * product_integral(grid, endpoint_flux, endpoint_cmf)
    solar_rgb = solar_xyz @ model.xyz_to_rgb.T
    if np.any(solar_rgb <= 0):
        raise ValueError("reference solar spectrum cannot be represented by positive native RGB light channels")
    evidence = {
        "source": source,
        "cie_sha256": sha256(model.source),
        "convention_sha256": sha256(convention_path),
        "solar_xyz_lux": solar_xyz.tolist(),
        "solar_rgb_lux": solar_rgb.tolist(),
        "bands_nm": list(bands),
        "weights_xyz_lux_sr": weights.tolist(),
        "band_limited_weights_xyz_lux_sr": limited.tolist(),
        "grid_rows": len(grid),
        "interpolation": "piecewise linear between nominal band centres; constant endpoint extension outside the measured span",
        "integration": "exact Simpson integration of each cubic source-flux / observer / band-basis product on their full union of knots",
        "scope": "monthly water-leaving radiance at the retrieval convention; not a complete bidirectional model or simulated-date measurement",
    }
    return model, weights, limited, solar_rgb, evidence


def convert(bands, bias, rmsd, model, weights, limited, solar_rgb):
    xyz = bands @ weights
    rgb, flags = model.display_rgb(xyz)
    reflectance = np.pi * rgb / solar_rgb
    return {
        "xyz": xyz,
        "bias_xyz": bias @ weights,
        "rmsd_bound_xyz": rmsd @ abs(weights),
        "tail_sensitivity_xyz": bands @ (weights - limited),
        "reflectance": reflectance,
        "gamut_mapped": flags["out_of_gamut"],
        "material_supported": np.isfinite(reflectance).all(axis=-1) & (reflectance >= 0).all(axis=-1) & (reflectance <= 1).all(axis=-1),
    }


def nasa_contract(manifest_path, config, period):
    manifest_path = Path(manifest_path)
    source = json.loads(manifest_path.read_text())
    if source.get("status") != "complete":
        raise ValueError("NASA acquisition manifest is incomplete")
    selected = {}
    excluded = []
    for record in source["records"]:
        if record["source"]["metadata"]["collection"] != config["collection"]:
            continue
        path = Path(record["audit"])
        if sha256(path) != record["audit_sha256"]:
            raise ValueError("NASA source audit changed")
        audit = json.loads(path.read_text())
        attributes = audit["attributes"]
        if audit["source_sha256"] != record["source"]["sha256"]:
            raise ValueError("NASA audit belongs to different source bytes")
        if not attributes["time_coverage_start"].startswith(period):
            raise ValueError("NASA observation period differs from requested reference period")
        found = False
        for name, field in audit["variables"].items():
            attrs = field["attributes"]
            if attrs.get("standard_name") != config["standard_name"]:
                continue
            if attrs.get("units") != config["units"] or field["dimensions"] != ["lat", "lon"]:
                raise ValueError("NASA reflectance units or dimensions differ from the declared contract")
            wavelength = float(attrs["wavelength"])
            if not np.isfinite(wavelength) or wavelength in selected:
                raise ValueError("NASA spectral wavelengths must be finite and unique")
            selected[wavelength] = {
                "name": name,
                "source": record["source"],
                "audit_path": str(path),
                "audit_sha256": record["audit_sha256"],
                "field": field,
                "attributes": attributes,
            }
            found = True
        if not found:
            excluded.append({"path": record["source"]["path"], "reason": "not the configured water-leaving reflectance standard_name"})
    if len(selected) < 2:
        raise ValueError("NASA reflectance source contains insufficient spectral bands")
    records = [selected[key] for key in sorted(selected)]
    for record in records:
        if record["field"]["shape"] != records[0]["field"]["shape"]:
            raise ValueError("NASA reflectance grids differ")
        for name in ("time_coverage_start", "time_coverage_end", "processing_version", "map_projection"):
            if record["attributes"][name] != records[0]["attributes"][name]:
                raise ValueError(f"NASA band identity differs: {name}")
    return {
        "schema": "observatory-ocean-source-contract-v1",
        "provider": "NASA MODIS Aqua",
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256(manifest_path),
        "selection": "all retained variables matching the configured water-leaving reflectance standard_name; no band list or spatial reduction",
        "records": records,
        "excluded": excluded,
        "bands_nm": sorted(selected),
        "shape": records[0]["field"]["shape"],
        "time_coordinate": {
            "start": records[0]["attributes"]["time_coverage_start"],
            "end": records[0]["attributes"]["time_coverage_end"],
            "kind": "monthly composite observation coverage, not simulated-date measurement",
        },
        "uncertainty": "not supplied in these retained L3 mapped files; bias and RMSD remain NaN, never zero",
        "observation_count": "not supplied in these retained L3 mapped files; source support is declared packed fill/range validity",
    }


def decode_packed(raw, attributes):
    raw = np.asarray(raw)
    valid = np.isfinite(raw)
    for name in ("_FillValue", "missing_value"):
        if name in attributes:
            valid &= ~np.isin(raw, np.atleast_1d(attributes[name]))
    bounds = attributes.get("valid_range", [attributes.get("valid_min"), attributes.get("valid_max")])
    if bounds[0] is not None:
        valid &= raw >= bounds[0]
    if bounds[1] is not None:
        valid &= raw <= bounds[1]
    values = raw.astype(np.float64) * attributes.get("scale_factor", 1.0) + attributes.get("add_offset", 0.0)
    valid &= np.isfinite(values)
    return np.where(valid, values, np.nan), valid


def nasa_grid(latitude, longitude, attributes):
    latitude = np.asarray(latitude)
    longitude = np.asarray(longitude)
    if (
        latitude.ndim != 1
        or longitude.ndim != 1
        or not np.isfinite(latitude).all()
        or not np.isfinite(longitude).all()
        or not np.all(np.diff(latitude) < 0)
        or not np.all(np.diff(longitude) > 0)
    ):
        raise ValueError("NASA coordinate orientation, duplicates or values are invalid")
    if attributes["map_projection"] != "Equidistant Cylindrical":
        raise ValueError("unsupported NASA mapped projection")
    west = float(attributes["westernmost_longitude"])
    east = float(attributes["easternmost_longitude"])
    south = float(attributes["southernmost_latitude"])
    north = float(attributes["northernmost_latitude"])
    dx = (east - west) / len(longitude)
    dy = (north - south) / len(latitude)
    expected_lon = west + (np.arange(len(longitude)) + 0.5) * dx
    expected_lat = north - (np.arange(len(latitude)) + 0.5) * dy
    precision = max(np.finfo(latitude.dtype).eps, np.finfo(longitude.dtype).eps)
    tolerance = knob("OBS_NASA_COORDINATE_PRECISION_ULPS", 4.0) * precision * max(abs(west), abs(east), abs(south), abs(north))
    np.testing.assert_allclose(latitude, expected_lat, rtol=0, atol=tolerance)
    np.testing.assert_allclose(longitude, expected_lon, rtol=0, atol=tolerance)
    return {
        "west": west,
        "north": north,
        "dx": dx,
        "dy": dy,
        "maximum_coordinate_rounding_deg": max(float(np.max(abs(latitude - expected_lat))), float(np.max(abs(longitude - expected_lon)))),
        "coordinate_tolerance_deg": tolerance,
        "definition": "native Equidistant Cylindrical cell centers from exact source bounds and dimensions; stored float coordinates checked at source precision",
    }
