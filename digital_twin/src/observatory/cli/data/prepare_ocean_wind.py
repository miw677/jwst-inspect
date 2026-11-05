"""Prepare complete hourly wind grids with retained source identities and time coordinates."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import netCDF4
import numpy as np
from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, sha256, utc
from observatory.nasa_coordinates import decode_coordinate


def main(args):
    started = time.perf_counter()
    validation = json.loads(args.validation.read_text())
    source_path = Path(validation["manifest"])
    source = json.loads(source_path.read_text())
    config_path = study / "config/observatory/nasa_ocean_sources.json"
    config = json.loads(config_path.read_text())["wind"]
    if validation["status"] != "passed" or validation["manifest_sha256"] != sha256(source_path):
        raise ValueError("wind preparation requires unchanged validated source acquisition")
    if validation["config_sha256"] != sha256(config_path):
        raise ValueError("validated NASA source definitions changed")
    selected = sorted(
        (item["source"] for item in source["records"] if item["source"]["metadata"]["collection"] == config["collection"]),
        key=lambda item: item["metadata"]["start"],
    )
    identity = {
        "validation_sha256": sha256(args.validation),
        "source_sha256": sha256(source_path),
        "code_sha256": sha256(__file__),
        "coordinates_sha256": sha256(study / "src/observatory/nasa_coordinates.py"),
        "config_sha256": sha256(config_path),
        "numpy": np.__version__,
        "netCDF4": netCDF4.__version__,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out = args.attempt / "outputs/ocean/wind" / key
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        result = json.loads(manifest_path.read_text())
        if not all(sha256(row["path"]) == row["sha256"] for row in result["blocks"]):
            raise ValueError("prepared wind checkpoint changed")
        atomic_json(out.parent / "latest.json", {"directory": str(out), "sha256": sha256(manifest_path)})
        print(
            f"Ocean wind cache hit path={manifest_path} created_at={result['created_at']} age_s={time.time() - manifest_path.stat().st_mtime:.1f}", flush=True
        )
        return
    print(f"Ocean wind preparation start files={len(selected)} output={out} units={config['units']}", flush=True)
    blocks = []
    epochs = []
    reference_latitude = reference_longitude = None
    for source_record in tqdm(selected, desc="Retain hourly wind grids"):
        path = out / (source_record["sha256"] + ".npz")
        receipt = path.with_suffix(".json")
        if receipt.exists():
            block = json.loads(receipt.read_text())
            if sha256(path) != block["sha256"]:
                raise ValueError("prepared wind checkpoint changed")
            print(
                f"Ocean wind resume source={source_record['path']} created_at={block['created_at']} age_s={time.time() - receipt.stat().st_mtime:.1f}",
                flush=True,
            )
        else:
            if sha256(source_record["path"]) != source_record["sha256"]:
                raise ValueError("NASA wind source identity changed")
            with netCDF4.Dataset(source_record["path"]) as dataset:
                latitude = decode_coordinate(dataset.variables["lat"])
                longitude = decode_coordinate(dataset.variables["lon"])
                field = dataset.variables["time"]
                dates = netCDF4.num2date(decode_coordinate(field), field.units, getattr(field, "calendar", "standard"))
                times = np.array([date.isoformat() for date in dates], dtype="datetime64[s]")
                components = []
                for name in config["components"].values():
                    field = dataset.variables[name]
                    if field.units != config["units"] or field.dimensions != ("time", "lat", "lon"):
                        raise ValueError("wind component convention changed")
                    component = np.ma.asarray(field[:]).filled(np.nan)
                    if component.dtype != np.float32:
                        raise ValueError("review source precision before preparing a different wind dtype")
                    components.append(component)
                wind = np.stack(components, axis=-1)
            temporary = path.with_suffix(".partial.npz")
            np.savez_compressed(temporary, wind_m_s=wind, utc=times, latitude_deg=latitude, longitude_deg=longitude)
            temporary.replace(path)
            block = {
                "path": str(path),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "source": source_record,
                "time_centers_utc": [str(value) for value in times],
                "shape": list(wind.shape),
                "missing_vectors": int((~np.isfinite(wind).all(axis=-1)).sum()),
                "created_at": utc(),
            }
            atomic_json(receipt, block)
        with np.load(path) as checkpoint:
            latitude = checkpoint["latitude_deg"]
            longitude = checkpoint["longitude_deg"]
            if reference_latitude is None:
                reference_latitude = latitude
                reference_longitude = longitude
            if not np.array_equal(latitude, reference_latitude) or not np.array_equal(longitude, reference_longitude):
                raise ValueError("hourly wind coordinate grids differ")
        epochs.extend(block["time_centers_utc"])
        blocks.append(block)
        atomic_json(
            out / "progress.json",
            {
                "completed_files": len(blocks),
                "total_files": len(selected),
                "time_centers": len(epochs),
                "elapsed_s": time.perf_counter() - started,
                "updated_at": utc(),
            },
        )
        print(
            f"Ocean wind prepared file={len(blocks)}/{len(selected)} missing_vectors={block['missing_vectors']} elapsed_s={time.perf_counter() - started:.3f}",
            flush=True,
        )
    epochs = np.array(epochs, dtype="datetime64[s]")
    if len(epochs) != validation["wind_time_centers"]["count"] or not np.all(
        np.diff(epochs).astype("timedelta64[s]").astype(int) == validation["wind_time_centers"]["interval_seconds"]
    ):
        raise ValueError("prepared wind coverage differs from validation")
    result = {
        "status": "prepared",
        "identity": identity,
        "source_validation": str(args.validation),
        "source_manifest": str(source_path),
        "blocks": blocks,
        "components": list(config["components"]),
        "units": config["units"],
        "frame": "local geodetic east and north at the source latitude and longitude",
        "time": validation["wind_time_centers"],
        "latitude_deg": reference_latitude.tolist(),
        "longitude_deg": reference_longitude.tolist(),
        "cleaning": "source float32 values retained exactly; unavailable vectors remain NaN, with no fill or speed clipping",
        "interpretation": config["interpretation"],
        "scope": "complete retained reference-period winds; not a wave field or a validated specular material",
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
        "job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(manifest_path, result)
    atomic_json(out.parent / "latest.json", {"directory": str(out), "sha256": sha256(manifest_path)})
    print(f"Ocean wind ready files={len(blocks)} time_centers={len(epochs)} elapsed_s={result['elapsed_s']:.3f} manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    main(parser.parse_args())
