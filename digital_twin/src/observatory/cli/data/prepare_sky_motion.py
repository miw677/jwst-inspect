"""Compile source-preserving double-precision catalog motion for the native GPU path."""

import argparse
import hashlib
import json
from pathlib import Path

import erfa
import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.astrometry import motion_parameters
from observatory.common import atomic_json, sha256


def main(root):
    catalog = root / "outputs/sky/catalog"
    source = json.loads((catalog / "manifest.json").read_text())
    identity = {
        "catalog_sha256": sha256(catalog / "manifest.json"),
        "astrometry_sha256": sha256(study / "src/observatory/astrometry.py"),
        "erfa": erfa.version.erfa_version,
        "pyerfa": erfa.__version__,
        "implementation_sha256": sha256(Path(__file__)),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = root / "outputs/sky/motion" / key
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(catalog.glob("ra_*.npy")):
        records = np.load(path, allow_pickle=False)
        parameters, flags = motion_parameters(records)
        destination = output / path.name
        with destination.with_suffix(".tmp").open("wb") as f:
            np.save(f, parameters, allow_pickle=False)
        destination.with_suffix(".tmp").replace(destination)
        id_path = output / (path.stem + "_ids.npy")
        identities = np.column_stack((records["catalog"].astype(np.int64), records["source_id"]))
        with id_path.with_suffix(".tmp").open("wb") as f:
            np.save(f, identities, allow_pickle=False)
        id_path.with_suffix(".tmp").replace(id_path)
        rows.append(
            {
                "path": str(destination),
                "sha256": sha256(destination),
                "ids_path": str(id_path),
                "ids_sha256": sha256(id_path),
                "source_path": str(path),
                "source_sha256": sha256(path),
                "rows": len(records),
                "flags": {name: int(mask.sum()) for name, mask in flags.items()},
            }
        )
        print(f"Sky motion tile ready rows={len(records)} path={destination}", flush=True)
    constants = {
        "au_m": erfa.DAU,
        "au_light_time_jyear": erfa.AULT / erfa.DAYSEC / erfa.DJY,
        "jyear_days": erfa.DJY,
        "j2000_jd": 2451545.0,
        "j2000_year": 2000.0,
    }
    atomic_json(
        output / "manifest.json",
        {
            "identity": identity,
            "key": key,
            "tiles": rows,
            "columns": ["p_x", "p_y", "p_z", "motion_x_rad_jyear", "motion_y_rad_jyear", "motion_z_rad_jyear", "parallax_rad", "catalog_epoch_jyear"],
            "constants": constants,
            "source_algorithm": "vendor/erfa/pmpx.c; ERFA 2.0.1, derived from SOFA",
            "preserved_rows": sum(row["rows"] for row in rows),
        },
    )
    atomic_json(root / "outputs/sky/motion/latest.json", {"directory": str(output), "key": key})
    print(f"Sky motion preparation complete rows={sum(row['rows'] for row in rows)} path={output}/manifest.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    main(parser.parse_args().attempt)
