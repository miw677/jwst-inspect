"""Overcoat thickness against the published OTE throughput: the four-mirror product of the protected-gold reflectance, scaled by a flat factor and a short-wavelength term that falls as the fourth power of wavelength, fitted at every thickness on a grid by linear least squares in the two scales. The fit is a consistency check of an assumed thickness, not a measurement of it, because the budget's own losses are not separable from the coating."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from dtlib import thinfilm


def read_table(tar_path: Path, member: str) -> dict[str, Any]:
    """The throughput table and its provenance header from the published reference-data archive, read without extracting it."""
    from astropy.io import fits

    with tarfile.open(tar_path) as archive:
        payload = archive.extractfile(member).read()
    with fits.open(io.BytesIO(payload)) as hdus:
        header = {key: str(hdus[0].header.get(key, "")) for key in ("TELESCOP", "REFTYPE", "COMPNAME", "PEDIGREE", "LITREF", "LITREF2", "AUTHOR", "DESCRIP", "VERIFIED")}
        table = hdus[1].data
        wavelength = np.asarray(table["wavelength"], dtype=np.float64)
        throughput = np.asarray(table["throughput"], dtype=np.float64)
    return {"wavelength_um": wavelength, "throughput": throughput, "header": header, "member": member, "rows": len(wavelength)}


def fit(wavelength_um: np.ndarray, throughput: np.ndarray, metal_index: dict[str, Any], film_index: dict[str, Any], thicknesses_nm: np.ndarray, *,
        mirrors: int, reference_um: float, short_wavelength_term: bool, device: bool) -> list[dict[str, Any]]:
    """Residual and scales of the throughput model at every thickness on the grid."""
    grid_nm = np.asarray(wavelength_um, dtype=np.float64) * 1000.0
    metal, metal_outside = thinfilm.complex_index(metal_index, grid_nm)
    film, film_outside = thinfilm.complex_index(film_index, grid_nm)
    if metal_outside > 0 or film_outside > 0:
        raise ValueError(f"the fit window leaves the measured tables: metal outside fraction {metal_outside}, film outside fraction {film_outside}")
    shape = (np.asarray(reference_um) / np.asarray(wavelength_um)) ** 4
    rows = []
    for thickness in thicknesses_nm:
        product = np.asarray(thinfilm.overcoated_reflectance(metal, film, float(thickness), grid_nm, device=device), dtype=np.float64) ** mirrors
        design = np.stack([product, product * shape], axis=1) if short_wavelength_term else product[:, None]
        scales, *_ = np.linalg.lstsq(design, throughput, rcond=None)
        residual = throughput - design @ scales
        rows.append({"thickness_nm": float(thickness), "rms": float(np.sqrt((residual ** 2).mean())), "flat_scale": float(scales[0]), "short_wavelength_scale": float(scales[1]) if short_wavelength_term else 0.0, "max_abs_residual": float(np.abs(residual).max())})
    return rows


def interval(rows: list[dict[str, Any]], factor: float) -> dict[str, Any]:
    """The best thickness and the thinnest and thickest whose residual is within the factor of the best."""
    rms = np.array([r["rms"] for r in rows])
    thickness = np.array([r["thickness_nm"] for r in rows])
    best = int(np.argmin(rms))
    inside = thickness[rms <= factor * rms[best]]
    return {"best_nm": float(thickness[best]), "best_rms": float(rms[best]), "factor": factor, "low_nm": float(inside.min()), "high_nm": float(inside.max()),
            "at_grid_edge": bool(inside.min() <= thickness.min() or inside.max() >= thickness.max())}


def rms_at(rows: list[dict[str, Any]], thickness_nm: float) -> float:
    """The residual at one grid thickness; a thickness off the grid is an error."""
    for row in rows:
        if abs(row["thickness_nm"] - thickness_nm) < 1e-9:
            return row["rms"]
    raise ValueError(f"{thickness_nm} nm is not on the fit grid")
