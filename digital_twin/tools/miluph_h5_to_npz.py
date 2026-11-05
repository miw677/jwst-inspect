#!/usr/bin/env python
"""Convert selected datasets of a miluphcuda HDF5 dump to a NumPy archive, optionally keeping only a thin |y| slice."""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np


def main():
    """Read the dump, filter, and write the archive atomically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump")
    parser.add_argument("archive")
    parser.add_argument("--fields", default="x,v,rho,e,p,p_min,p_max,material_type,time")
    parser.add_argument("--slice-y", type=float, default=None, help="keep particles with |y| below this half-width (m)")
    args = parser.parse_args()
    with h5py.File(args.dump, "r") as f:
        data = {k: f[k][()] for k in args.fields.split(",") if k in f}
    if args.slice_y is not None:
        keep = np.abs(data["x"][:, 1]) < args.slice_y
        data = {k: (v[keep] if getattr(v, "shape", ()) and v.shape[0] == keep.shape[0] else v) for k, v in data.items()}
    tmp = Path(args.archive + ".part.npz")
    np.savez(tmp, **data)
    tmp.replace(args.archive)
    print(f"[h5_to_npz] {args.dump} -> {args.archive} fields={sorted(data)} rows={len(data['x'])} h5py={h5py.__version__} python={sys.version.split()[0]}")


if __name__ == "__main__":
    main()
