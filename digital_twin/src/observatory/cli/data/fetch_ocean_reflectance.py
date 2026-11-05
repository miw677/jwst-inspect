"""Retain complete native-resolution ocean reflectance bands, uncertainty and coverage."""

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
from scipy.io import netcdf_file
from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, fetch_directory, knob, sha256, utc
from observatory.inputs import fetch


def audit(path, variable, shape, epoch):
    with netcdf_file(path, "r", mmap=False) as dataset:
        if variable not in dataset.variables:
            raise ValueError(f"provider response lacks {variable}")
        field = dataset.variables[variable]
        values = np.array(field.data, copy=True)
        if values.shape != (1, *shape):
            raise ValueError(f"provider response changed global native shape: {values.shape} expected={(1, *shape)}")
        time_value = float(dataset.variables["time"].data[0])
        time_units = dataset.variables["time"].units.decode()
        if time_units != "seconds since 1970-01-01T00:00:00Z":
            raise ValueError(f"unexpected ocean time units: {time_units}")
        actual = str(np.datetime64("1970-01-01T00:00:00") + np.timedelta64(round(time_value), "s")) + "Z"
        if actual != epoch:
            raise ValueError(f"ocean monthly time coordinate differs: {actual} expected={epoch}")
        latitude = np.array(dataset.variables["latitude"].data, copy=True)
        longitude = np.array(dataset.variables["longitude"].data, copy=True)
        if len(np.unique(latitude)) != len(latitude) or len(np.unique(longitude)) != len(longitude):
            raise ValueError("duplicate ocean coordinate samples")
        if not np.all(np.diff(latitude) < 0) or not np.all(np.diff(longitude) > 0):
            raise ValueError("unexpected ocean coordinate orientation")
        invalid = ~np.isfinite(values)
        fill = getattr(field, "_FillValue", None)
        if fill is not None:
            invalid |= values == fill
        finite = values[~invalid]
        if not len(finite):
            raise ValueError(f"no measured values in {variable}")
        attrs = {name: (value.decode() if isinstance(value, bytes) else np.asarray(value).tolist()) for name, value in field._attributes.items()}
        return {
            "variable": variable,
            "shape": list(values.shape),
            "attributes": attrs,
            "time_coordinate": epoch,
            "valid_samples": int(len(finite)),
            "missing_samples": int(invalid.sum()),
            "negative_samples": int(np.count_nonzero(finite < 0)),
            "minimum": float(finite.min()),
            "maximum": float(finite.max()),
            "quantiles": {str(q): float(np.quantile(finite, q)) for q in (0.0, 0.01, 0.5, 0.99, 1.0)},
            "latitude_bounds": [float(latitude.min()), float(latitude.max())],
            "longitude_bounds": [float(longitude.min()), float(longitude.max())],
            "latitude_step": float(np.median(np.diff(latitude))),
            "longitude_step": float(np.median(np.diff(longitude))),
            "cleaning": "none; preserve retrievals and fill values in the source file",
        }


def main(args):
    config_path = study / "config/observatory/ocean_sources.json"
    config = json.loads(config_path.read_text())
    directory = fetch_directory(args.attempt, "ocean") / "cci_v6" / args.period
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "metadata.json"
    source = fetch(config["metadata_url"], metadata_path, {"purpose": config["selection"]})
    table = json.loads(metadata_path.read_text())["table"]
    attrs = {}
    dimensions = {}
    for kind, name, key, dtype, value in table["rows"]:
        if kind == "attribute":
            attrs.setdefault(name, {})[key] = value
        elif kind == "dimension":
            dimensions[name] = int(re.search(r"nValues=(\d+)", value).group(1))
    bands = sorted(
        (name for name, data in attrs.items() if data.get("standard_name") == config["reflectance_standard_name"]),
        key=lambda name: float(attrs[name]["wavelength"]),
    )
    if not bands:
        raise ValueError("provider metadata contains no spectral water-leaving reflectance")
    if any(attrs[name].get("units") != config["unit"] for name in bands):
        raise ValueError("reflectance units differ from the declared source contract")
    variables = []
    for band in bands:
        variables.append(band)
        for name in attrs[band]["ancillary_variables"].split():
            if name not in attrs:
                raise ValueError(f"provider omitted declared uncertainty {name}")
            variables.append(name)
    count = config["observation_count_variable"]
    if count not in attrs:
        raise ValueError("provider omitted observation counts")
    variables.append(count)
    if len(set(variables)) != len(variables):
        raise ValueError("duplicate ocean variable selection")
    times = directory / "times.csv"
    fetch(config["data_url"] + ".csv?time", times)
    with times.open() as stream:
        available = [row["time"] for row in csv.DictReader(stream) if row["time"].startswith(args.period + "-")]
    if len(available) != 1:
        raise ValueError(f"period must select exactly one provider monthly coordinate: {available}")
    epoch = available[0]
    selection = f"[({epoch})][0:1:{dimensions['latitude'] - 1}][0:1:{dimensions['longitude'] - 1}]"
    records = []
    started = time.perf_counter()
    print(
        f"Ocean source selection period={args.period} coordinate={epoch} variables={len(variables)} shape={[dimensions['latitude'], dimensions['longitude']]} job={os.environ.get('SLURM_JOB_ID')} output={directory}",
        flush=True,
    )
    for variable in tqdm(variables, desc="Ocean reflectance sources"):
        path = directory / (variable + ".nc")
        url = config["data_url"] + ".nc?" + quote(variable + selection, safe="")
        record = fetch(
            url,
            path,
            {
                "license": attrs["NC_GLOBAL"]["license"],
                "provider": config["provider"],
                "variable": variable,
                "time_coordinate": epoch,
                "duration": attrs["NC_GLOBAL"].get("time_coverage_duration"),
                "native_shape": [dimensions["latitude"], dimensions["longitude"]],
                "interpretation": config["interpretation"],
                "metadata_sha256": source["sha256"],
            },
        )
        summary = audit(path, variable, [dimensions["latitude"], dimensions["longitude"]], epoch)
        records.append({"source": record, "audit": summary})
        atomic_json(path.with_suffix(".audit.json"), summary)
        atomic_json(
            directory / "manifest.json",
            {
                "status": "complete" if len(records) == len(variables) else "in progress",
                "config": config,
                "config_sha256": sha256(config_path),
                "metadata": source,
                "time_coordinate": epoch,
                "records": records,
                "selected_variables": variables,
                "bands": bands,
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "updated_at": utc(),
                "elapsed_s": time.perf_counter() - started,
                "scope": "retained spectral observations and uncertainty; no derived RGB or validated rendering material",
            },
        )
        print(
            f"Ocean source audited variable={variable} valid={summary['valid_samples']} missing={summary['missing_samples']} negative={summary['negative_samples']} elapsed_s={time.perf_counter() - started}",
            flush=True,
        )
    print(f"Ocean source retention complete manifest={directory}/manifest.json elapsed_s={time.perf_counter() - started}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--period", default=knob("OBS_OCEAN_REFERENCE_PERIOD", "2025-09"))
    args = parser.parse_args()
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", args.period):
        raise ValueError("ocean reference period must use YYYY-MM")
    main(args)
