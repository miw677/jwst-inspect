"""Join measured spectral photometry and explicitly uncertain catalog-colour estimates."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.colorimetry import Colorimetry
from observatory.common import atomic_json, input_directory, knob, sha256
from observatory.inputs import fetch


def templates(colour, magnitude, xyz, mask, ids, label):
    # Empirical conversion preserves missing spectra as estimates with measured population scatter.
    stride = knob("OBS_PHOTOMETRY_HOLDOUT_MODULUS", 5)
    width = knob("OBS_PHOTOMETRY_COLOUR_BIN_MAG", 0.05)
    minimum = knob("OBS_PHOTOMETRY_BIN_MIN_SOURCES", 32)
    quantiles = [knob("OBS_PHOTOMETRY_LOWER_QUANTILE", 0.05), knob("OBS_PHOTOMETRY_UPPER_QUANTILE", 0.95)]
    valid = mask & np.isfinite(colour) & np.isfinite(magnitude) & np.isfinite(xyz).all(axis=1) & (xyz > 0).all(axis=1)
    train = valid & (ids % stride != 0)
    test = valid & ~train
    if np.count_nonzero(train) < minimum:
        raise ValueError(f"insufficient measured sources for {label} calibration")
    bins = np.floor(colour[train] / width).astype(np.int64)
    zero = xyz[train] * 10 ** (0.4 * magnitude[train, None])
    order = np.argsort(bins)
    bins = bins[order]
    zero = zero[order]
    unique, start, count = np.unique(bins, return_index=True, return_counts=True)
    models = []
    for b, s, n in zip(unique, start, count, strict=False):
        if n < minimum:
            continue
        sample = zero[s : s + n]
        models.append(
            {
                "colour": float((b + 0.5) * width),
                "count": int(n),
                "xyz_zero": np.median(sample, axis=0).tolist(),
                "population_interval": np.quantile(sample, quantiles, axis=0).tolist(),
            }
        )
    if not models:
        raise ValueError(f"no supported colour bins for {label}")
    global_model = {"xyz_zero": np.median(zero, axis=0).tolist(), "population_interval": np.quantile(zero, quantiles, axis=0).tolist()}
    model = {
        "label": label,
        "bins": models,
        "marginal": global_model,
        "bin_width_mag": width,
        "minimum_sources": minimum,
        "population_quantiles": quantiles,
        "holdout_selection": f"source_id modulo {stride} equals zero",
        "train_sources": int(train.sum()),
        "test_sources": int(test.sum()),
    }
    predicted, _, _ = estimate(model, colour[test], magnitude[test])
    relative = np.abs(predicted - xyz[test]) / xyz[test]
    model["heldout_absolute_relative_error_xyz"] = {str(q): np.quantile(relative, q, axis=0).tolist() for q in (0.5, 0.95, 0.99)}
    model["uncertainty_kind"] = (
        "empirical stellar-population interval, not an individual measurement confidence interval; extrapolation and variability are unmodeled"
    )
    return model


def estimate(model, colour, magnitude):
    values = np.array([row["colour"] for row in model["bins"]])
    middle = np.searchsorted(values, colour).clip(0, len(values) - 1)
    left = np.maximum(middle - 1, 0)
    nearest = np.where(np.abs(values[left] - colour) < np.abs(values[middle] - colour), left, middle)
    xyz = np.array([row["xyz_zero"] for row in model["bins"]])[nearest]
    interval = np.array([row["population_interval"] for row in model["bins"]])[nearest]
    unsupported = ~np.isfinite(colour) | (colour < values[0] - model["bin_width_mag"] / 2) | (colour > values[-1] + model["bin_width_mag"] / 2)
    xyz[unsupported] = model["marginal"]["xyz_zero"]
    interval[unsupported] = model["marginal"]["population_interval"]
    factor = 10 ** (-0.4 * np.asarray(magnitude))
    return xyz * factor[:, None], interval * factor[:, None, None], unsupported


def main(root):
    spectral_root = Path(json.loads((root / "outputs/sky/spectral_colors/latest.json").read_text())["directory"])
    spectral = json.loads((spectral_root / "manifest.json").read_text())
    if not spectral["complete_archive_processed"]:
        raise RuntimeError("wait for the complete selected spectra archive")
    catalog_path = root / "outputs/sky/catalog/manifest.json"
    catalog = json.loads(catalog_path.read_text())
    motion_root = Path(json.loads((root / "outputs/sky/motion/latest.json").read_text())["directory"])
    motion = json.loads((motion_root / "manifest.json").read_text())
    hip_limit = knob("OBS_HIPPARCOS_MAGNITUDE", 6.0)
    query = f"SELECT hip,vmag,b_v,e_b_v,r_b_v FROM public.hipparcos WHERE vmag < {hip_limit:g}"
    hip_path = input_directory(root, "sky") / "hipparcos_johnson.csv"
    fetch(
        "https://gea.esac.esa.int/tap-server/tap/sync?" + urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}),
        hip_path,
        {"query": query, "purpose": "retain published Johnson colour; do not substitute Tycho BT-VT"},
    )
    identity = {
        "spectra_manifest_sha256": sha256(spectral_root / "manifest.json"),
        "catalog_sha256": sha256(catalog_path),
        "motion_sha256": sha256(motion_root / "manifest.json"),
        "hipparcos_johnson_sha256": sha256(hip_path),
        "gspc_sha256": sha256(input_directory(root, "sky") / "photometry/selected.csv"),
        "source_sha256": sha256(Path(__file__)),
        "colorimetry_sha256": sha256(study / "src/observatory/colorimetry.py"),
        "configuration_sha256": sha256(study / "config/observatory/radiometry.json"),
        "knobs": {
            name: knob(name, default)
            for name, default in [
                ("OBS_PHOTOMETRY_HOLDOUT_MODULUS", 5),
                ("OBS_PHOTOMETRY_COLOUR_BIN_MAG", 0.05),
                ("OBS_PHOTOMETRY_BIN_MIN_SOURCES", 32),
                ("OBS_PHOTOMETRY_LOWER_QUANTILE", 0.05),
                ("OBS_PHOTOMETRY_UPPER_QUANTILE", 0.95),
            ]
        },
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = root / "outputs/sky/radiometry" / key
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for row in manifest["tiles"]:
            if sha256(row["path"]) != row["sha256"]:
                raise ValueError("radiometric tile cache checksum mismatch")
        atomic_json(root / "outputs/sky/radiometry/latest.json", {"directory": str(output), "key": key})
        print(f"Radiometric catalog cache hit path={manifest_path}", flush=True)
        return
    records = []
    for tile in catalog["tiles"]:
        if sha256(tile["path"]) != tile["sha256"]:
            raise ValueError("astrometric catalog checksum changed")
        records.append(np.load(tile["path"], allow_pickle=False))
    records = np.concatenate(records)
    xyz = np.full((len(records), 3), np.nan)
    errors = xyz.copy()
    gaia = np.flatnonzero(records["catalog"] == 0)
    order = gaia[np.argsort(records["source_id"][gaia])]
    ids = records["source_id"][order]

    def lookup(selected):
        selected = np.asarray(selected, dtype=np.int64)
        positions = np.searchsorted(ids, selected)
        if np.any(positions >= len(ids)) or not np.array_equal(ids[positions], selected):
            raise ValueError("spectral source is absent from the astrometric selection")
        return order[positions]

    total = 0
    for file in spectral["files"]:
        path = Path(file["output_path"])
        if sha256(path) != file["output_sha256"]:
            raise ValueError(f"spectral colours changed: {path}")
        rows = list(csv.DictReader(path.open()))
        if rows:
            positions = lookup([row["source_id"] for row in rows])
            if np.any(np.isfinite(xyz[positions, 1])):
                raise ValueError("duplicate spectral source across archives")
            xyz[positions] = [[float(row[f"{channel}_lux"]) for channel in "xyz"] for row in rows]
            errors[positions] = [[float(row[f"{channel}_error_upper_lux"]) for channel in "xyz"] for row in rows]
            total += len(rows)
        if total and total // knob("OBS_PHOTOMETRY_PROGRESS_ROWS", 250000) != (total - len(rows)) // knob("OBS_PHOTOMETRY_PROGRESS_ROWS", 250000):
            print(f"Joined spectral sources={total} expected={spectral['selected_rows']}", flush=True)
    if total != spectral["selected_rows"]:
        raise ValueError("joined spectral source count mismatch")
    measured = np.isfinite(xyz).all(axis=1) & (xyz[:, 1] > 0)
    gspc = np.full((len(records), 3), np.nan)
    with (input_directory(root, "sky") / "photometry/selected.csv").open() as f:
        for row in csv.DictReader(f):
            if row["b_jkc_flag"] == "1" and row["v_jkc_flag"] == "1" and row["b_jkc_mag"] and row["v_jkc_mag"]:
                source_id = int(row["source_id"])
                position = np.searchsorted(ids, source_id)
                if position >= len(ids) or ids[position] != source_id:
                    raise ValueError("synthetic photometry source is absent from catalog selection")
                i = order[position]
                gspc[i] = [float(row["b_jkc_mag"]) - float(row["v_jkc_mag"]), float(row["v_jkc_mag"]), 1.0]
    gaia_model = templates(
        records["blue_magnitude"] - records["red_magnitude"],
        records["magnitude"],
        xyz,
        measured & (records["catalog"] == 0),
        records["source_id"],
        "Gaia BP-RP and G to XYZ",
    )
    hip_model = templates(gspc[:, 0], gspc[:, 1], xyz, measured & (gspc[:, 2] == 1), records["source_id"], "Johnson B-V and V to XYZ")
    atomic_json(output / "photometry_models.json", {"gaia": gaia_model, "hipparcos": hip_model})
    hip = {int(row["hip"]): row for row in csv.DictReader(hip_path.open())}
    interval = np.stack((xyz - errors, xyz + errors), axis=1)
    method = np.zeros(len(records), dtype=np.uint8)
    for catalog_id, model in ((0, gaia_model), (1, hip_model)):
        selected = np.flatnonzero(~measured & (records["catalog"] == catalog_id))
        colour = records["blue_magnitude"][selected] - records["red_magnitude"][selected]
        if catalog_id == 1:
            colour = np.array([float(hip[int(records["source_id"][i])]["b_v"]) if hip[int(records["source_id"][i])]["b_v"] else np.nan for i in selected])
        values, bounds, unsupported = estimate(model, colour, records["magnitude"][selected])
        xyz[selected] = values
        interval[selected] = bounds
        method[selected] = np.where(unsupported, 3, 1 + catalog_id)
    colour_model = Colorimetry(root)
    rgb, flags = colour_model.display_rgb(xyz)
    if not np.isfinite(rgb).all() or np.any(rgb < 0) or np.any(flags["invalid_photopic_flux"]):
        raise ValueError("invalid final radiometric catalog")
    dtype = np.dtype(
        [
            ("catalog", "u1"),
            ("source_id", "i8"),
            ("xyz_lux", "f8", (3,)),
            ("xyz_lower_lux", "f8", (3,)),
            ("xyz_upper_lux", "f8", (3,)),
            ("rgb_lux", "f4", (3,)),
            ("method", "u1"),
            ("out_of_gamut", "?"),
        ]
    )
    rows = []
    offset = 0
    for tile, motion_tile in zip(catalog["tiles"], motion["tiles"], strict=False):
        n = tile["rows"]
        slice_ = slice(offset, offset + n)
        data = np.empty(n, dtype=dtype)
        data["catalog"] = records["catalog"][slice_]
        data["source_id"] = records["source_id"][slice_]
        expected = np.column_stack((data["catalog"], data["source_id"]))
        if not np.array_equal(expected, np.load(motion_tile["ids_path"], allow_pickle=False)):
            raise ValueError("motion and photometry tile source ordering differs")
        data["xyz_lux"] = xyz[slice_]
        data["xyz_lower_lux"] = interval[slice_, 0]
        data["xyz_upper_lux"] = interval[slice_, 1]
        data["rgb_lux"] = rgb[slice_]
        data["method"] = method[slice_]
        data["out_of_gamut"] = flags["out_of_gamut"][slice_]
        destination = output / Path(tile["path"]).name
        with destination.with_suffix(".tmp").open("wb") as f:
            np.save(f, data, allow_pickle=False)
        destination.with_suffix(".tmp").replace(destination)
        rows.append(
            {
                "path": str(destination),
                "sha256": sha256(destination),
                "rows": n,
                "motion": motion_tile,
                "method_counts": {str(i): int(np.count_nonzero(data["method"] == i)) for i in range(4)},
            }
        )
        offset += n
    manifest = {
        "schema": "observatory-stellar-radiometry-v1",
        "identity": identity,
        "key": key,
        "tiles": rows,
        "rows": len(records),
        "method_counts": {str(i): int(np.count_nonzero(method == i)) for i in range(4)},
        "methods": {
            "0": "measured Gaia XP spectral integration; marginal errors combined as fully correlated upper bounds",
            "1": "estimated from Gaia colour and magnitude using retained empirical calibration",
            "2": "estimated from Hipparcos Johnson colour and magnitude using retained empirical calibration",
            "3": "estimated from magnitude and marginal stellar population; colour unsupported",
        },
        "photometry_model": str(output / "photometry_models.json"),
        "photometry_model_sha256": sha256(output / "photometry_models.json"),
        "constants": motion["constants"],
        "limitations": [
            "Gaia mean observations do not reconstruct source variability",
            "population intervals are not confidence intervals for individual estimates",
            "observer-distance flux variation is not yet applied",
            "Gaia/CIE wavelength air-vacuum convention sensitivity remains pending",
        ],
        "radiometric_unit": "photopic lux, linear Rec.709 tristimulus equivalent irradiance",
        "source_epochs": "retained astrometric catalog epochs; photometry uses mission mean observations",
    }
    atomic_json(manifest_path, manifest)
    atomic_json(root / "outputs/sky/radiometry/latest.json", {"directory": str(output), "key": key})
    print(f"Radiometric catalog ready rows={len(records)} methods={manifest['method_counts']} path={manifest_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    main(parser.parse_args().attempt)
