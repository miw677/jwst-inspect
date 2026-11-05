"""Preserve the complete EGM96 source and prepare its normalized coefficients."""

import argparse
import zipfile
from pathlib import Path

import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, sha256
from observatory.inputs import fetch

p = argparse.ArgumentParser()
p.add_argument("--attempt", required=True, type=Path)
a = p.parse_args()
root = a.attempt / "inputs/gravity"
archive = root / "egm96.zip"
source = fetch("https://earth-info.nga.mil/php/download.php?file=egm-96spherical", archive, {"purpose": "complete Earth gravity potential coefficients"})
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        target = root / "source" / info.filename
        if not target.resolve().is_relative_to((root / "source").resolve()):
            raise ValueError("unsafe archive member")
        if not info.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(info)
            if not target.exists() or target.read_bytes() != data:
                target.write_bytes(data)
data = np.loadtxt(root / "source/EGM96")
degree = int(data[:, 0].max())
expected = (degree + 1) * (degree + 2) // 2 - 3
if len(data) != expected or len(np.unique(data[:, :2], axis=0)) != expected or not np.isfinite(data).all():
    raise ValueError("incomplete or invalid EGM96 coefficients")
coefficients = np.zeros((2, degree + 1, degree + 1))
for n, m, c, s, *errors in data:
    coefficients[:, int(n), int(m)] = [c, s]
np.save(root / "egm96_coefficients.npy", coefficients)
atomic_json(
    root / "egm96.json",
    {
        "source": source,
        "coefficients_sha256": sha256(root / "egm96_coefficients.npy"),
        "raw_sha256": sha256(root / "source/EGM96"),
        "degree": degree,
        "rows": len(data),
        "normalization": "fully normalized real 4-pi; no Condon-Shortley phase",
        "coefficient_origin": "Earth center of mass; degree zero omitted for combination with the planetary point mass",
        "reference_radius_m": 6378136.3,
        "reference_gm_m3_s2": 398600441500000.0,
        "constants_source": "https://science.gsfc.nasa.gov/sed/content/uploadFiles/publication_files/EGM96_NASA-TP-1998-206861.pdf",
        "constants_section": "3.3.1 equations 6 and 7",
        "solid_tides": "not included, matching the published JWST early-flight model",
    },
)
print(f"EGM96 audit passed: degree={degree} rows={len(data)} original={root / 'source/EGM96'}", flush=True)
