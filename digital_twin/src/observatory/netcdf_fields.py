"""Copy one packed Level-3 field, its packing attributes and its latitude axis out of a netCDF file unchanged, for the interpreter that carries netCDF4; decoding happens where the array is reduced."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PACKING = ("_FillValue", "valid_min", "valid_max", "scale_factor", "add_offset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--variable", required=True)
    parser.add_argument("--out", required=True, type=Path, help="npz written atomically, with a json sidecar of the packing attributes")
    args = parser.parse_args()
    import netCDF4

    with netCDF4.Dataset(args.file) as dataset:
        dataset.set_auto_maskandscale(False)
        variable = dataset.variables[args.variable]
        raw = np.asarray(variable[:])
        latitude = np.asarray(dataset.variables["lat"][:], dtype=np.float64)
        missing = [name for name in PACKING if not hasattr(variable, name)]
        if missing:
            raise ValueError(f"{args.file}:{args.variable} lacks packing attributes {missing}")
        attributes = {name: (getattr(variable, name).item() if hasattr(getattr(variable, name), "item") else getattr(variable, name)) for name in PACKING}
        extra = {name: str(getattr(variable, name)) for name in ("long_name", "units", "standard_name", "wavelength") if hasattr(variable, name)}
    if raw.ndim != 2 or raw.shape[0] != latitude.shape[0]:
        raise ValueError(f"{args.file}:{args.variable} is not a latitude-major grid: {raw.shape} against {latitude.shape}")
    temporary = args.out.with_name(args.out.name + ".partial.npz")
    np.savez(temporary, raw=raw, latitude=latitude)
    temporary.replace(args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    sidecar = {"file": str(args.file), "variable": args.variable, "shape": list(raw.shape), "dtype": str(raw.dtype), "packing": attributes, "attributes": extra, "npz": str(args.out), "npz_sha256": digest}
    args.out.with_suffix(".json").write_text(json.dumps(sidecar, indent=1))
    print(f"netcdf field {args.variable} shape={raw.shape} dtype={raw.dtype} packing={attributes} out={args.out} sha256={digest[:12]}", flush=True)


if __name__ == "__main__":
    main()
