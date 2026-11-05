"""Retain full-resolution ocean colour, uncertainty and explicit missing support."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

import netCDF4
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.io import netcdf_file
from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, input_directory, knob, sha256, utc
from observatory.ocean_color import convert, decode_packed, nasa_contract, nasa_grid, solar_weights


def read(dataset, name, start, stop):
    variable = dataset.variables[name]
    values = np.array(variable.data[0, start:stop], dtype=np.float64, copy=True)
    valid = np.isfinite(values)
    for attribute in ("_FillValue", "missing_value"):
        marker = getattr(variable, attribute, None)
        if marker is not None:
            valid &= values != marker
    values[~valid] = np.nan
    return values


def main(root, provider="cci", source_path=None, activate=True):
    started = time.perf_counter()
    period = knob("OBS_OCEAN_REFERENCE_PERIOD", "2025-09")
    contract = None
    if provider == "nasa":
        if source_path is None:
            raise ValueError("NASA preparation requires --source-manifest identifying retained acquisition evidence")
        contract = nasa_contract(source_path, json.loads((study / "config/observatory/nasa_ocean_sources.json").read_text())["reflectance"], period)
        records = {
            row["name"]: {"source": row["source"], "audit": {"shape": row["field"]["shape"], "attributes": row["field"]["attributes"]}}
            for row in contract["records"]
        }
        names = list(records)
        bands = contract["bands_nm"]
        source = {"time_coordinate": contract["time_coordinate"]}
    else:
        source_path = source_path or input_directory(root, "ocean") / "cci_v6" / period / "manifest.json"
        source = json.loads(source_path.read_text())
        if source["status"] != "complete":
            raise ValueError("ocean source acquisition is incomplete")
        records = {row["audit"]["variable"]: row for row in source["records"]}
        names = sorted(source["bands"], key=lambda name: float(records[name]["audit"]["attributes"]["wavelength"]))
        bands = [float(records[name]["audit"]["attributes"]["wavelength"]) for name in names]
    source_path = Path(source_path)
    identity = {
        "provider": provider,
        "source_contract": contract,
        "netcdf4": netCDF4.__version__,
        "source_config_sha256": sha256(study / "config/observatory/nasa_ocean_sources.json") if provider == "nasa" else None,
        "coordinate_precision_ulps": knob("OBS_NASA_COORDINATE_PRECISION_ULPS", 4.0),
        "source_sha256": sha256(source_path),
        "solar_manifest_sha256": sha256(input_directory(root, "solar") / "hsrs/manifest.json"),
        "code": {
            name: sha256(path)
            for name, path in [
                ("prepare", Path(__file__)),
                ("color", study / "src/observatory/ocean_color.py"),
                ("spectral", study / "src/observatory/spectral_response.py"),
                ("colorimetry", study / "src/observatory/colorimetry.py"),
            ]
        },
        "conventions_sha256": sha256(study / "config/observatory/spectral_conventions.json"),
        "radiometry_sha256": sha256(study / "config/observatory/radiometry.json"),
        "row_block": knob("OBS_OCEAN_COLOR_ROW_BLOCK", 128),
        "numpy": np.__version__,
        "rasterio": rasterio.__version__,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out = root / "outputs/ocean/color" / key
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    lease = (out / ".writer.lock").open("a")
    fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if manifest_path.exists():
        result = json.loads(manifest_path.read_text())
        if not all(sha256(row["path"]) == row["sha256"] for row in result["artifacts"]):
            raise ValueError("ocean colour artifact checksum changed")
        if activate:
            atomic_json(root / "outputs/ocean/color/latest.json", {"directory": str(out), "sha256": sha256(manifest_path)})
        print(f"Ocean colour cache hit path={manifest_path} age_s={time.time() - manifest_path.stat().st_mtime}", flush=True)
        return
    print(f"Ocean colour preparation start source={source_path} output={out} period={period}", flush=True)
    for row in tqdm(records.values(), desc="Ocean source checksums"):
        if sha256(row["source"]["path"]) != row["source"]["sha256"]:
            raise ValueError("ocean source checksum changed")
    model, weights, limited, solar_rgb, spectral = solar_weights(root, bands)
    atomic_json(out / "spectral_response.json", spectral)
    if contract:
        atomic_json(out / "source_contract.json", contract)
    height, width = records[names[0]]["audit"]["shape"][-2:]
    counts = dict.fromkeys(("source_valid", "uncertainty_valid", "gamut_mapped", "material_unsupported"), 0)
    blocks = []
    with ExitStack() as stack:
        if provider == "nasa":
            datasets = {name: stack.enter_context(netCDF4.Dataset(row["source"]["path"])) for name, row in records.items()}
            for dataset in datasets.values():
                dataset.set_auto_maskandscale(False)
            latitude = np.array(datasets[names[0]].variables["lat"][:])
            longitude = np.array(datasets[names[0]].variables["lon"][:])
            lat_name = "lat"
            lon_name = "lon"
            grid = nasa_grid(latitude, longitude, contract["records"][0]["attributes"])
            coordinates = out / "native_coordinates.npz"
            temporary = coordinates.with_suffix(".partial.npz")
            np.savez_compressed(temporary, latitude=latitude, longitude=longitude)
            temporary.replace(coordinates)
        else:
            datasets = {name: stack.enter_context(netcdf_file(row["source"]["path"], "r", mmap=True)) for name, row in records.items()}
            latitude = np.array(datasets[names[0]].variables["latitude"].data, copy=True)
            longitude = np.array(datasets[names[0]].variables["longitude"].data, copy=True)
            lat_name = "latitude"
            lon_name = "longitude"
            grid = None
        for name, dataset in datasets.items():
            if not np.array_equal(dataset.variables[lat_name][:], latitude) or not np.array_equal(dataset.variables[lon_name][:], longitude):
                raise ValueError(f"ocean coordinate mismatch: {name}")
        for start in tqdm(range(0, height, identity["row_block"]), desc="Ocean spectral response"):
            stop = min(height, start + identity["row_block"])
            path = out / f"rows_{start}_{stop}.npz"
            receipt = path.with_suffix(".json")
            if receipt.exists():
                block = json.loads(receipt.read_text())
                if sha256(path) != block["sha256"]:
                    raise ValueError("ocean colour checkpoint changed")
                print(f"Ocean colour resume rows={start}:{stop} age_s={time.time() - receipt.stat().st_mtime}", flush=True)
            else:
                if provider == "nasa":
                    values = np.stack(
                        [decode_packed(datasets[name].variables[name][start:stop], records[name]["audit"]["attributes"])[0] for name in names], axis=-1
                    )
                    bias = np.full_like(values, np.nan)
                    rmsd = np.full_like(values, np.nan)
                    observations = np.full(values.shape[:-1], np.nan)
                    valid = np.isfinite(values).all(axis=-1) & (values >= 0).all(axis=-1)
                else:
                    values = np.stack([read(datasets[name], name, start, stop) for name in names], axis=-1)
                    bias = np.stack([read(datasets[name + "_bias"], name + "_bias", start, stop) for name in names], axis=-1)
                    rmsd = np.stack([read(datasets[name + "_rmsd"], name + "_rmsd", start, stop) for name in names], axis=-1)
                    observations = read(datasets[source["config"]["observation_count_variable"]], source["config"]["observation_count_variable"], start, stop)
                    valid = np.isfinite(values).all(axis=-1) & (values >= 0).all(axis=-1) & np.isfinite(observations) & (observations > 0)
                uncertainty = np.isfinite(bias).all(axis=-1) & np.isfinite(rmsd).all(axis=-1) & (rmsd >= 0).all(axis=-1) & valid
                result = convert(np.where(valid[..., None], values, np.nan), bias, rmsd, model, weights, limited, solar_rgb)
                usable = valid & result.pop("material_supported")
                gamut = result.pop("gamut_mapped") & valid
                flags = valid.astype(np.uint8) + 2 * uncertainty.astype(np.uint8) + 4 * gamut.astype(np.uint8) + 8 * usable.astype(np.uint8)
                arrays = {
                    name: np.where((uncertainty if name in ("bias_xyz", "rmsd_bound_xyz") else valid)[..., None], value, np.nan).astype(np.float32)
                    for name, value in result.items()
                }
                arrays["flags"] = flags
                arrays["source_rrs"] = values.astype(np.float32)
                arrays["observations"] = observations.astype(np.float32)
                temporary = path.with_suffix(".partial.npz")
                np.savez_compressed(temporary, **arrays)
                temporary.replace(path)
                block = {
                    "path": str(path),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                    "start": start,
                    "stop": stop,
                    "counts": {
                        "source_valid": int(valid.sum()),
                        "uncertainty_valid": int(uncertainty.sum()),
                        "gamut_mapped": int(gamut.sum()),
                        "material_unsupported": int((valid & ~usable).sum()),
                    },
                }
                atomic_json(receipt, block)
            for name in counts:
                counts[name] += block["counts"][name]
            blocks.append(block)
            atomic_json(
                out / "progress.json",
                {
                    "phase": "spectral conversion",
                    "rows": stop,
                    "total_rows": height,
                    "elapsed_s": time.perf_counter() - started,
                    "utc": utc(),
                    "counts": counts,
                },
            )
    if grid:
        transform = from_origin(grid["west"], grid["north"], grid["dx"], grid["dy"])
    else:
        dx = float(np.median(np.diff(longitude)))
        dy = float(-np.median(np.diff(latitude)))
        transform = from_origin(float(longitude[0] - dx / 2), float(latitude[0] + dy / 2), dx, dy)
        for expected, actual in [(longitude, transform.c + (np.arange(width) + 0.5) * dx), (latitude, transform.f - (np.arange(height) + 0.5) * dy)]:
            np.testing.assert_allclose(expected, actual, rtol=0, atol=knob("OBS_OCEAN_COORDINATE_TOL_DEG", 1e-9))
    texture = out / "reflectance.tif"
    temporary = texture.with_suffix(".partial.tif")
    with rasterio.open(
        temporary,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        tiled=True,
        compress="deflate",
        predictor=3,
        BIGTIFF="IF_SAFER",
    ) as output:
        output.update_tags(
            reference_period=period,
            model="Lambert-equivalent water-leaving reflectance under retained solar spectrum; endpoint-held spectral extension",
            alpha="available source coverage; zero is missing, never black measured water",
            missing="RGB storage zero where alpha zero; rendering must report and handle missing support separately",
            # attempt-relative, so the texture names no account's folder once it is published or hydrated
            source_manifest=str(source_path.relative_to(root)) if source_path.is_relative_to(root) else str(source_path),
        )
        for block in tqdm(blocks, desc="Native ocean texture"):
            with np.load(block["path"]) as data:
                usable = (data["flags"] & 8) != 0
                rgb = np.where(usable[..., None], data["reflectance"], 0.0)
                rgba = np.concatenate((rgb, usable[..., None].astype(np.float32)), axis=-1)
                output.write(np.moveaxis(rgba, -1, 0), window=Window(0, block["start"], width, block["stop"] - block["start"]))
    temporary.replace(texture)
    artifacts = [
        {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
        for path in (texture, out / "spectral_response.json", *([out / "source_contract.json", coordinates] if contract else []))
    ]
    result = {
        "provider": provider,
        "source_contract": contract,
        "grid": grid,
        "status": "prepared",
        "identity": identity,
        "source_manifest": str(source_path),
        "source_time_coordinate": source["time_coordinate"],
        "reference_period": period,
        "shape": [height, width],
        "counts": counts,
        "flags": {
            "1": "complete nonnegative spectral retrieval with observations where supplied; packed fill/range support for NASA",
            "2": "bias and nonnegative RMSD present",
            "4": "luminance-preserving RGB gamut mapping applied",
            "8": "reflectance representable within passive RGB bounds",
        },
        "blocks": blocks,
        "artifacts": artifacts,
        "texture": str(texture),
        "spectral": spectral,
        "uncertainty": (
            contract["uncertainty"]
            if contract
            else "retain signed bias and fully correlated linear RMSD envelope; no independent-error assumption; spectral tail scenario difference is sensitivity, not an uncertainty bound"
        ),
        "material": "Lambert-equivalent diffuse term pi*water-leaving RGB / incident solar RGB; dielectric glint is separate; angular retrieval/BRDF, atmosphere and native material response remain unvalidated",
        "missing": "no spatial inpainting; unavailable pixels remain explicitly invalid",
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
        "job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(manifest_path, result)
    if activate:
        atomic_json(root / "outputs/ocean/color/latest.json", {"directory": str(out), "sha256": sha256(manifest_path)})
    print(f"Ocean colour prepared counts={counts} elapsed_s={result['elapsed_s']} evidence={manifest_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--source", choices=("cci", "nasa"), default="cci")
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--no-activate", action="store_true")
    args = parser.parse_args()
    main(args.attempt, args.source, args.source_manifest, not args.no_activate)
